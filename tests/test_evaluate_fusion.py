"""Tests for the fusion evaluator. Owner: A.

All tests use synthetic prediction CSVs; no audio, model weights or real data.
"""

import csv
import json
import sys

import numpy as np
import pytest

from core.schemas import DATASET_LABELS, NUM_CLASSES, UNCERTAIN_LABEL
from experiments import evaluate_fusion as ef

COLUMNS = [
    "sample_id",
    "split",
    "y_true",
    "available",
    *[f"p_{label}" for label in DATASET_LABELS],
    "pred_label",
    "latency_ms",
    "quality",
]


def one_hot(label: str) -> list[float]:
    vector = [0.0] * NUM_CLASSES
    vector[DATASET_LABELS.index(label)] = 1.0
    return vector


def write_predictions(path, rows, *, columns=None, decimals=6):
    """Write contract-format rows. ``rows`` is a list of dicts."""
    columns = columns or COLUMNS
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for row in rows:
            available = row.get("available", True)
            if available:
                probabilities = [
                    f"{value:.{decimals}f}" for value in row["probabilities"]
                ]
                label = row.get("pred_label") or DATASET_LABELS[
                    int(np.argmax(row["probabilities"]))
                ]
                confidence = f"{max(row['probabilities']):.{decimals}f}"
            else:
                probabilities = [""] * NUM_CLASSES
                label = UNCERTAIN_LABEL
                confidence = "0"
            values = {
                "sample_id": row["sample_id"],
                "split": row.get("split", "test"),
                "y_true": row["y_true"],
                "available": str(available),
                "pred_label": label,
                "latency_ms": row.get("latency_ms", 1.0)
                if isinstance(row.get("latency_ms"), str)
                else f"{row.get('latency_ms', 1.0):.3f}",
                "quality": row.get("quality", 1.0)
                if isinstance(row.get("quality"), str)
                else f"{row.get('quality', 1.0):.6f}",
                "confidence": confidence,
            }
            for column, value in zip(ef.PROBABILITY_COLUMNS, probabilities, strict=True):
                values[column] = value
            writer.writerow([values[column] for column in columns])
    return path


def make_rows(specs, split="test"):
    """``specs`` is a list of (sample_id, truth, acoustic_label, text_label)."""
    acoustic, text = [], []
    for sample_id, truth, acoustic_label, text_label in specs:
        acoustic.append(
            {
                "sample_id": sample_id,
                "split": split,
                "y_true": truth,
                "probabilities": one_hot(acoustic_label)
                if acoustic_label
                else None,
                "available": acoustic_label is not None,
            }
        )
        text.append(
            {
                "sample_id": sample_id,
                "split": split,
                "y_true": truth,
                "probabilities": one_hot(text_label) if text_label else None,
                "available": text_label is not None,
            }
        )
    return acoustic, text


# --- reading and alignment -------------------------------------------------


def test_reads_and_validates_contract_rows(tmp_path):
    path = write_predictions(
        tmp_path / "pred.csv",
        [
            {
                "sample_id": "a",
                "y_true": "happy",
                "probabilities": [0.2, 0.1, 0.1, 0.4, 0.1, 0.05, 0.05],
            },
            {"sample_id": "b", "y_true": "sad", "available": False},
        ],
    )
    rows = ef.read_predictions(path)

    assert [row.sample_id for row in rows] == ["a", "b"]
    assert rows[0].available and rows[0].pred_label == "neutral"
    assert rows[0].probabilities.sum() == pytest.approx(1.0)
    assert rows[1].available is False and rows[1].probabilities is None
    assert rows[1].pred_label == UNCERTAIN_LABEL


def test_rounding_drift_within_tolerance_is_renormalised(tmp_path):
    # Seven 6-decimal values can sum to 0.999999 or 1.000001.
    values = [0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142857, 0.142858]
    path = write_predictions(
        tmp_path / "pred.csv",
        [{"sample_id": "a", "y_true": "happy", "probabilities": values}],
    )
    rows = ef.read_predictions(path)
    assert rows[0].probabilities.sum() == pytest.approx(1.0)


def test_large_sum_error_is_rejected(tmp_path):
    path = write_predictions(
        tmp_path / "pred.csv",
        [
            {
                "sample_id": "a",
                "y_true": "happy",
                "probabilities": [0.5] * NUM_CLASSES,
            }
        ],
    )
    with pytest.raises(ValueError, match="sum to 1"):
        ef.read_predictions(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda row: row.update(y_true="uncertain"), "invalid y_true"),
        (lambda row: row.update(split="holdout"), "invalid split"),
        (lambda row: row.update(available="maybe"), "available"),
        (lambda row: row.update(pred_label="sad"), "argmax"),
        (lambda row: row.update(quality="1.5"), "quality"),
        (lambda row: row.update(latency_ms="-1"), "latency"),
    ],
)
def test_invalid_rows_raise(tmp_path, mutate, message):
    row = {
        "sample_id": "a",
        "y_true": "happy",
        "probabilities": one_hot("happy"),
    }
    mutate(row)
    path = write_predictions(tmp_path / "pred.csv", [row])
    with pytest.raises(ValueError, match=message):
        ef.read_predictions(path)


def test_duplicate_and_missing_columns_are_rejected(tmp_path):
    row = {"sample_id": "a", "y_true": "happy", "probabilities": one_hot("happy")}
    path = write_predictions(tmp_path / "dup.csv", [row, row])
    with pytest.raises(ValueError, match="duplicate sample_id"):
        ef.read_predictions(path)

    columns = [c for c in COLUMNS if c != "p_fearful"]
    path = write_predictions(tmp_path / "missing.csv", [row], columns=columns)
    with pytest.raises(ValueError, match="missing columns"):
        ef.read_predictions(path)


def test_align_requires_same_ids_and_labels(tmp_path):
    acoustic = ef.read_predictions(
        write_predictions(
            tmp_path / "a.csv",
            [{"sample_id": "a", "y_true": "happy", "probabilities": one_hot("happy")}],
        )
    )
    text = ef.read_predictions(
        write_predictions(
            tmp_path / "t.csv",
            [{"sample_id": "b", "y_true": "happy", "probabilities": one_hot("happy")}],
        )
    )
    with pytest.raises(ValueError, match="not aligned"):
        ef.align_predictions(acoustic, text)

    mismatch = ef.read_predictions(
        write_predictions(
            tmp_path / "m.csv",
            [{"sample_id": "a", "y_true": "sad", "probabilities": one_hot("happy")}],
        )
    )
    with pytest.raises(ValueError, match="y_true mismatch"):
        ef.align_predictions(acoustic, mismatch)


def test_align_filters_split_and_sorts_by_sample_id(tmp_path):
    specs = [
        ("z", "happy", "happy", "happy"),
        ("a", "sad", "sad", "sad"),
        ("v", "angry", "angry", "angry"),
    ]
    acoustic, text = make_rows(specs, split="test")
    acoustic[2]["split"] = text[2]["split"] = "val"
    a = ef.read_predictions(write_predictions(tmp_path / "a.csv", acoustic))
    t = ef.read_predictions(write_predictions(tmp_path / "t.csv", text))

    test_rows = ef.align_predictions(a, t, split="test")
    assert [row["sample_id"] for row in test_rows] == ["a", "z"]
    assert all(row["split"] == "test" for row in test_rows)


# --- metric contract -------------------------------------------------------


def test_hand_computed_three_row_case(tmp_path):
    # alpha=0.5 with one-hot branches: happy + sad -> tie, earliest label wins.
    specs = [
        ("s1", "happy", "happy", "happy"),  # both correct
        ("s2", "sad", "happy", "sad"),  # conflict; fused tie -> happy, wrong
        ("s3", "angry", "angry", None),  # text unavailable -> acoustic only
    ]
    acoustic, text = make_rows(specs)
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)

    summary = ef.evaluate(
        acoustic_path=a_path, text_path=t_path, split="test",
        results_dir=tmp_path / "out",
    )

    acoustic_metrics = summary["variants"]["acoustic"]
    assert acoustic_metrics["full_accuracy"] == pytest.approx(2 / 3)
    assert acoustic_metrics["available"] == 3

    text_metrics = summary["variants"]["text"]
    # s3 has no text prediction: full-set counts it as an error.
    assert text_metrics["available"] == 2
    assert text_metrics["rejected"] == 1
    assert text_metrics["full_accuracy"] == pytest.approx(2 / 3)
    assert text_metrics["accepted_accuracy"] == pytest.approx(1.0)
    assert text_metrics["rejected_by_true_class"]["angry"] == 1
    assert text_metrics["full_set_metrics"]["per_class_support"] == {
        label: int(label in ("happy", "sad", "angry")) for label in DATASET_LABELS
    }

    fused = summary["variants"]["fixed_equal"]
    assert fused["full_accuracy"] == pytest.approx(2 / 3)
    assert fused["available"] == 3
    # s1 happy/happy -> happy; s2 tie -> happy (wrong); s3 acoustic-only angry.
    for label, row in zip(DATASET_LABELS, fused["confusion_matrix"], strict=True):
        assert sum(row) == fused["accepted_metrics"]["per_class_support"][label]
        assert (
            sum(row) + fused["rejected_by_true_class"][label]
            == fused["full_set_metrics"]["per_class_support"][label]
        )
    assert fused["full_set_metrics"]["per_class_support"]["angry"] == 1
    assert fused["scoring"]["core_variants"].startswith("no rejection")


def test_conflicting_branches_adaptive_uses_entropy_weight(tmp_path):
    # Acoustic one-hot happy (confidence 1) vs text uniform (confidence 0):
    # adaptive alpha -> 1, so the fused result follows the acoustic branch.
    uniform = [1 / NUM_CLASSES] * NUM_CLASSES
    acoustic, text = make_rows([("s1", "happy", "happy", "sad")])
    text[0]["probabilities"] = uniform
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)

    summary = ef.evaluate(
        acoustic_path=a_path, text_path=t_path, split="test",
        results_dir=tmp_path / "out",
    )
    adaptive = summary["variants"]["adaptive"]
    equal = summary["variants"]["fixed_equal"]
    # Acoustic happy (1/7) + text uniform (1/7) is a tie at alpha=0.5, and the
    # earliest label (happy) wins, so equal-weight is also correct here. The
    # difference shows in the confidence: the adaptive result keeps ~0.9.
    assert adaptive["full_accuracy"] == pytest.approx(1.0)
    assert equal["full_accuracy"] == pytest.approx(1.0)
    assert adaptive["accepted_metrics"]["macro_f1"] > 0
    assert summary["params"]["fixed_alpha"] == pytest.approx(0.5)
    from fusion import adaptive_fusion as af
    from core.schemas import EmotionResult
    acoustic_result = EmotionResult(
        np.array(acoustic[0]["probabilities"]), "happy", 1.0, 1.0
    )
    text_result = EmotionResult(np.array(uniform), "neutral", 1 / 7, 1.0)
    fused = af.fuse_emotions(acoustic_result, text_result)
    assert fused.acoustic_weight > 0.99


# --- parameter selection ---------------------------------------------------


def test_select_parameters_uses_validation_only(tmp_path, monkeypatch):
    # Validation: acoustic is right on s1 and wrong on s2; text is right on
    # both and much more confident. alpha -> 0 (text only) should win.
    specs = [
        ("s1", "happy", "happy", "happy"),
        ("s2", "sad", "happy", "sad"),
    ]
    acoustic, text = make_rows(specs, split="val")
    acoustic[0]["probabilities"] = [0.55, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]
    acoustic[1]["probabilities"] = [0.55, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05]
    text[0]["probabilities"] = [0.9, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01]
    text[1]["probabilities"] = [0.02, 0.9, 0.02, 0.02, 0.02, 0.01, 0.01]
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)

    params_path = tmp_path / "params.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_fusion.py",
            "--select",
            "--acoustic", str(a_path),
            "--text", str(t_path),
            "--params", str(params_path),
        ],
    )
    ef.main()

    selected = json.loads(params_path.read_text(encoding="utf-8"))
    assert selected["selected_on"] == "validation"
    assert selected["fixed_alpha"] in ef.ALPHA_GRID
    assert selected["fixed_alpha"] == 0.0
    assert len(selected["alpha_scan"]) == len(ef.ALPHA_GRID)
    # alpha=0 means "text only": both validation rows are correct, so the
    # macro-F1 is 1.0 for happy and sad and 0 for the other five classes.
    assert selected["alpha_scan"][0]["full_macro_f1"] == pytest.approx(2 / 7)
    assert selected["alpha_scan"][0]["full_accuracy"] == pytest.approx(1.0)


def test_select_requires_params_argument(tmp_path, monkeypatch):
    acoustic, text = make_rows([("s1", "happy", "happy", "happy")], split="val")
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_fusion.py", "--select", "--acoustic", str(a_path),
         "--text", str(t_path)],
    )
    with pytest.raises(SystemExit) as exc:
        ef.main()
    assert exc.value.code == 2


def test_rejection_variant_reports_coverage_and_accepted_accuracy(tmp_path):
    # s1: confident correct happy. s2: low-confidence wrong (uniform branches).
    specs = [
        ("s1", "happy", "happy", "happy"),
        ("s2", "sad", "sad", "sad"),
    ]
    acoustic, text = make_rows(specs)
    acoustic[0]["probabilities"] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005]
    text[0]["probabilities"] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005]
    # s2 has a true label of sad but both branches predict uniform: the fused
    # confidence is 1/7, below the 0.9 threshold, so it is rejected.
    uniform = [1 / NUM_CLASSES] * NUM_CLASSES
    acoustic[1]["probabilities"] = uniform
    text[1]["probabilities"] = uniform
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)
    summary = ef.evaluate(
        acoustic_path=a_path, text_path=t_path, split="test",
        params={
            "fixed_alpha": 0.5,
            "rejection_threshold": 0.9,
            "conflict_threshold": None,
        },
        results_dir=tmp_path / "out",
    )
    rejected = summary["variants"][ef.REJECTED_VARIANT]
    assert rejected["coverage"] == pytest.approx(0.5)
    assert rejected["accepted_accuracy"] == pytest.approx(1.0)
    assert rejected["rejected_by_true_class"]["sad"] == 1
    assert rejected["full_accuracy"] == pytest.approx(0.5)
    # Core variants stay free of rejection even when thresholds are set.
    assert summary["variants"]["adaptive"]["rejected"] == 0
    assert summary["variants"]["adaptive"]["coverage"] == pytest.approx(1.0)


def test_outputs_are_written(tmp_path):
    acoustic, text = make_rows([("s1", "happy", "happy", "sad")])
    a_path = write_predictions(tmp_path / "a.csv", acoustic)
    t_path = write_predictions(tmp_path / "t.csv", text)
    out = tmp_path / "out"
    ef.evaluate(acoustic_path=a_path, text_path=t_path, split="test", results_dir=out)

    summary = json.loads((out / "fusion_test_metrics.json").read_text(encoding="utf-8"))
    assert summary["split"] == "test" and summary["total"] == 1
    assert list(summary["variants"]) == list(ef.CORE_VARIANTS)
    with (out / "fusion_test_predictions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["sample_id"] == "s1" and rows[0]["variant"] == "adaptive"
    assert (out / "fusion_test_confusion.png").read_bytes().startswith(b"\x89PNG")
