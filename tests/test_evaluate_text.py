import csv
import json
import sys

import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    UNCERTAIN_LABEL,
    EmotionResult,
    validate_distribution,
)
from experiments import evaluate_text
from semantic.text_emotion import predict_text_batch


def write_metadata(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "split", "transcript", "emotion"])
        writer.writerows(rows)


def test_rejection_changes_recall_without_adding_a_prediction():
    rows = [{"emotion": label} for label in ("happy", "happy", "sad")]
    predicted = EmotionResult(np.eye(7)[0], "happy", 1.0, 0.0)
    rejected = EmotionResult(None, UNCERTAIN_LABEL, 0.0, 0.0, available=False)
    scores = evaluate_text.classification_metrics(
        rows, [predicted, rejected, predicted]
    )
    accepted = scores["accepted_metrics"]
    full = scores["full_set_metrics"]
    assert accepted["per_class_support"]["happy"] == 1
    assert full["per_class_support"]["happy"] == 2
    assert accepted["per_class_f1"]["happy"] == pytest.approx(2 / 3)
    assert full["per_class_f1"]["happy"] == pytest.approx(0.5)
    assert scores["full_macro_f1"] == pytest.approx(0.5 / 7)
    assert full["weighted_f1"] == pytest.approx(1 / 3)
    assert scores["confusion_matrix"][1][0] == 1
    for label, row in zip(DATASET_LABELS, scores["confusion_matrix"], strict=True):
        assert sum(row) == accepted["per_class_support"][label]
        assert (
            sum(row) + scores["rejected_by_true_class"][label]
            == full["per_class_support"][label]
        )


def test_macbert_cli_exports_fusion_rows(monkeypatch, tmp_path):
    metadata = tmp_path / "metadata.csv"
    write_metadata(
        metadata,
        [
            ("G00012/c", "val", "三", "sad"),
            ("G00001/b", "val", "[crying]", "angry"),
            ("G00003/d", "test", "四", "neutral"),
            ("G00001/a", "val", "[over/一]", "happy"),
            ("G00012/e", "val", "五", "happy"),
            ("G00012/f", "val", "六", "happy"),
        ],
    )
    batches = []
    # Rounding the first vector to six decimals would break the sum tolerance.
    scores = {
        "一": dict(
            neutral=0.4000004,
            happy=0.4000004,
            sad=0.1999984,
            angry=0.0000004,
            surprised=0.0000004,
            disgusted=0,
            fearful=0,
        ),
        "三": dict.fromkeys(DATASET_LABELS, 0.0) | {"happy": 1.0},
        "五": dict.fromkeys(DATASET_LABELS, 0.0) | {"happy": 0.7, "angry": 0.3},
    }

    class Backend:
        def __init__(self, checkpoint, *, device):
            assert checkpoint == tmp_path / "best"
            assert device == "cpu"

        def score_batch(self, texts):
            batches.append(texts)
            return [scores[text] for text in texts]

    monkeypatch.setattr(evaluate_text, "MacBERTEmotion", Backend)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_text.py",
            "--backend",
            "macbert",
            "--split",
            "val",
            "--metadata",
            str(metadata),
            "--results-dir",
            str(tmp_path),
            "--checkpoint",
            str(tmp_path / "best"),
            "--device",
            "cpu",
            "--batch-size",
            "3",
            "--limit",
            "4",
        ],
    )
    evaluate_text.main()
    assert batches == [["一", "三"], ["五"]]
    tag = "macbert_val_limit4"
    with (tmp_path / f"{tag}_predictions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as fh:
        reader = csv.DictReader(fh)
        columns = [f"p_{label}" for label in DATASET_LABELS]
        assert reader.fieldnames == [
            "sample_id",
            "split",
            "y_true",
            "available",
            *columns,
            "pred_label",
            "latency_ms",
            "quality",
            "confidence",
        ]
        rows = list(reader)
    assert [r["sample_id"] for r in rows] == [
        "G00001/a",
        "G00001/b",
        "G00012/c",
        "G00012/e",
    ]
    assert all(r["split"] == "val" for r in rows)
    assert [r["y_true"] for r in rows] == ["happy", "angry", "sad", "happy"]
    assert [r["pred_label"] for r in rows] == [
        "happy",
        UNCERTAIN_LABEL,
        "happy",
        "happy",
    ]
    assert rows[1]["available"] == "False"
    assert all(rows[1][key] == "" for key in columns)
    assert float(rows[1]["quality"]) == float(rows[1]["confidence"]) == 0
    for row, text in zip((rows[0], rows[2], rows[3]), ("一", "三", "五"), strict=True):
        vector = validate_distribution(np.array([float(row[key]) for key in columns]))
        np.testing.assert_allclose(
            vector, [scores[text][label] for label in DATASET_LABELS]
        )
        assert row["available"] == "True"
        assert float(row["confidence"]) == max(vector)
        assert float(row["quality"]) == 1

    summary = json.loads((tmp_path / f"{tag}_metrics.json").read_text(encoding="utf-8"))
    assert summary["total"] == 4 and summary["rejected"] == 1
    assert summary["coverage"] == 0.75 and summary["full_accuracy"] == 0.5
    full = summary["full_set_metrics"]
    assert full["accuracy"] == summary["full_accuracy"]
    assert full["macro_f1"] == summary["full_macro_f1"]
    assert full["per_class_support"]["angry"] == 1
    assert summary["rejected_by_true_class"]["angry"] == 1
    assert sum(map(sum, summary["confusion_matrix"])) == 3
    assert summary["inference_ms"] >= 0
    assert summary["mean_latency_ms"] == pytest.approx(summary["inference_ms"] / 3)
    metrics = summary["accepted_metrics"]
    assert metrics["accuracy"] == metrics["per_class_precision"]["happy"] == 2 / 3
    assert metrics["per_class_recall"]["happy"] == 1
    assert metrics["per_class_support"]["happy"] == 2
    assert metrics["per_class_f1"]["happy"] == pytest.approx(0.8)
    assert metrics["macro_f1"] == pytest.approx(0.8 / len(DATASET_LABELS))
    assert metrics["weighted_f1"] == pytest.approx(0.8 * 2 / 3)
    assert (tmp_path / f"{tag}_confusion.png").read_bytes().startswith(b"\x89PNG")


def test_all_empty_batch_retains_test_rows(monkeypatch, tmp_path):
    metadata = tmp_path / "metadata.csv"
    write_metadata(metadata, [("G00015/a", "test", "[laughing]", "sad")])
    monkeypatch.setenv("EMOVOICE_TEXT_EMOTION_MODEL_DIR", str(tmp_path))

    def backend(checkpoint, *, device):
        assert checkpoint == tmp_path
        return object()  # Any call to score_batch would fail.

    monkeypatch.setattr(evaluate_text, "MacBERTEmotion", backend)
    summary = evaluate_text.evaluate(metadata=metadata, results_dir=tmp_path)
    assert summary["accepted_metrics"] is None
    assert summary["full_set_metrics"]["per_class_support"]["sad"] == 1
    assert summary["rejected_by_true_class"]["sad"] == 1
    assert summary["full_macro_f1"] == 0
    assert summary["confusion_matrix"] == [[0] * 7 for _ in range(7)]
    assert (
        summary["coverage"] == summary["full_accuracy"] == summary["inference_ms"] == 0
    )
    assert (tmp_path / "macbert_test_confusion.png").is_file()


@pytest.mark.parametrize(
    "scores", [[], [{"happy": 1.0}], [dict.fromkeys(DATASET_LABELS, 0.1)]]
)
def test_invalid_batch_cannot_shift_or_pad_predictions(scores):
    class Backend:
        def score_batch(self, texts):
            return scores

    with pytest.raises(ValueError):
        predict_text_batch(["一"], backend=Backend())


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (("G00003/a", "test", "一", "happy"), "duplicate sample_id"),
        (("G00012/b", "test", "二", "sad"), "invalid split"),
        (("G00003/b", "test", "二", "uncertain"), "invalid emotion"),
    ],
)
def test_invalid_metadata(tmp_path, row, error):
    path = tmp_path / "metadata.csv"
    write_metadata(path, [("G00003/a", "test", "一", "happy"), row])
    with pytest.raises(ValueError, match=error):
        evaluate_text.load_split(path, "test", limit=1)


@pytest.mark.parametrize(
    ("option", "value"), [("--batch-size", "0"), ("--limit", "-1")]
)
def test_invalid_cli_range(monkeypatch, option, value):
    monkeypatch.setattr(sys, "argv", ["evaluate_text.py", option, value])
    with pytest.raises(SystemExit) as exc:
        evaluate_text.main()
    assert exc.value.code == 2
