"""Fuse acoustic and text predictions on one split. Owner: A.

Inputs are the two contract-format prediction CSVs:

- acoustic: ``experiments/evaluate_ser.py`` (or the HuBERT/traditional export)
- text:     ``experiments/evaluate_text.py`` (human or ASR transcripts)

Rows are joined one-to-one on ``sample_id``; ``split`` and ``y_true`` must
agree, and unmatched IDs are an error rather than silently dropped. The seven
``p_*`` columns are read by name in ``DATASET_LABELS`` order.

Usage (run from the repository root):

    # 1. choose the fixed weight and rejection thresholds on validation only
    python experiments/evaluate_fusion.py --select \\
        --acoustic experiments/results/hubert_val_predictions.csv \\
        --text experiments/results/macbert_val_predictions.csv \\
        --params experiments/results/fusion_params.json

    # 2. evaluate every variant on the fixed test split with those parameters
    python experiments/evaluate_fusion.py --split test \\
        --acoustic experiments/results/hubert_test_predictions.csv \\
        --text experiments/results/macbert_test_predictions.csv \\
        --params experiments/results/fusion_params.json

Core variants (acoustic, text, fixed_equal, fixed_optimal, adaptive) are
always reported without rejection, as the shared protocol requires. When the
parameter file carries a rejection threshold, the optional ``adaptive_rejected``
variant is reported separately with coverage and accepted-only accuracy.

Outputs under ``--results-dir``:

    fusion_<split>_metrics.json
    fusion_<split>_predictions.csv   (adaptive variant, one row per sample)
    fusion_<split>_confusion.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.schemas import (  # noqa: E402
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    EmotionResult,
    validate_distribution,
)
from experiments.evaluate_ser import compute_metrics  # noqa: E402
from fusion import adaptive_fusion, static_fusion  # noqa: E402
from fusion.conflict_detection import (  # noqa: E402
    JS_MAX,
    should_reject,
)

RESULTS_DIR = PROJECT_ROOT / "experiments/results"

PROBABILITY_COLUMNS = [f"p_{label}" for label in DATASET_LABELS]

# Fixed-weight search grid: alpha = acoustic weight, 0, 0.1, ..., 1.
ALPHA_GRID = tuple(round(step / 10, 1) for step in range(11))

# Rejection thresholds are searched on validation as quantiles of the
# validation confidence / conflict distributions. The grid starts with None
# (no rejection) so ties keep the core comparison free of rejection.
THRESHOLD_QUANTILES = (None, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)

# Core variants reported without rejection.
CORE_VARIANTS = ("acoustic", "text", "fixed_equal", "fixed_optimal", "adaptive")

# Optional rejection variant, reported separately from the core comparison.
REJECTED_VARIANT = "adaptive_rejected"

SCORING_RULES = {
    "core_variants": "no rejection; an unavailable branch or sample counts as an "
    "error in full-set accuracy and as a false negative for its true class",
    "rejected_variant": "rejected samples keep their distribution in the "
    "predictions CSV; coverage and accepted-only accuracy are reported "
    "separately from full-set accuracy",
}


class PredictionRow:
    """One parsed prediction row from a contract-format CSV."""

    __slots__ = (
        "sample_id",
        "split",
        "y_true",
        "available",
        "probabilities",
        "confidence",
        "pred_label",
        "latency_ms",
        "quality",
    )

    def __init__(
        self,
        sample_id,
        split,
        y_true,
        available,
        probabilities,
        confidence,
        pred_label,
        latency_ms,
        quality,
    ):
        self.sample_id = sample_id
        self.split = split
        self.y_true = y_true
        self.available = available
        self.probabilities = probabilities
        self.confidence = confidence
        self.pred_label = pred_label
        self.latency_ms = latency_ms
        self.quality = quality

    def to_result(self) -> EmotionResult:
        """Convert this row to the shared ``EmotionResult`` contract."""
        if not self.available:
            return EmotionResult(
                probabilities=None,
                label=UNCERTAIN_LABEL,
                confidence=0.0,
                latency_ms=self.latency_ms,
                available=False,
                quality=self.quality,
            )
        return EmotionResult(
            probabilities=self.probabilities,
            label=self.pred_label,
            confidence=self.confidence,
            latency_ms=self.latency_ms,
            available=True,
            quality=self.quality,
        )


# ``experiments/evaluate_ser.py`` writes probabilities rounded to six decimals,
# so a seven-class row can drift up to 7 * 0.5e-6 = 3.5e-6 from a unit sum.
# Rows within this tolerance are renormalised back into the shared contract;
# anything beyond it is a real contract violation and raises.
CSV_ROUNDING_TOLERANCE = 1e-5


def _parse_probabilities(row: dict, where: str, sample_id: str) -> np.ndarray:
    try:
        vector = np.array(
            [float(row[column]) for column in PROBABILITY_COLUMNS],
            dtype=np.float64,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: non-numeric probability for {sample_id}") from exc
    if not np.all(np.isfinite(vector)) or np.any(vector < 0.0):
        raise ValueError(
            f"{where}: {sample_id}.probabilities contains non-finite or negative values"
        )
    total = float(vector.sum())
    if total <= 0.0 or abs(total - 1.0) > CSV_ROUNDING_TOLERANCE:
        raise ValueError(
            f"{where}: {sample_id}.probabilities must sum to 1 within "
            f"{CSV_ROUNDING_TOLERANCE}, got {total}"
        )
    # Renormalise every row, not only the ones that fail the 1e-6 contract:
    # a vector summing to 1.000001 passes validation but a convex combination
    # of two such vectors can drift past the tolerance inside fusion.
    return validate_distribution(vector / total, f"{where}: {sample_id}.probabilities")


def _parse_bool(value: str) -> bool:
    text = (value or "").strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no", ""):
        return False
    raise ValueError(f"invalid available flag: {value!r}")


def read_predictions(path: Path) -> list[PredictionRow]:
    """Read a contract-format prediction CSV into ``PredictionRow`` objects."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"prediction CSV not found: {path}")

    rows: list[PredictionRow] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        required = {
            "sample_id",
            "split",
            "y_true",
            "available",
            "pred_label",
            "latency_ms",
            "quality",
            *PROBABILITY_COLUMNS,
        }
        missing = required.difference(fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        has_confidence = "confidence" in fieldnames
        for line, row in enumerate(reader, 2):
            where = f"{path}:{line}"
            sample_id = (row["sample_id"] or "").strip()
            if not sample_id:
                raise ValueError(f"{where}: empty sample_id")
            if sample_id in seen:
                raise ValueError(f"{where}: duplicate sample_id {sample_id!r}")
            seen.add(sample_id)

            y_true = (row["y_true"] or "").strip()
            if y_true not in DATASET_LABELS:
                raise ValueError(f"{where}: invalid y_true {y_true!r} for {sample_id}")
            split = (row["split"] or "").strip()
            if split not in ("train", "val", "test"):
                raise ValueError(f"{where}: invalid split {split!r} for {sample_id}")

            available = _parse_bool(row["available"])
            try:
                latency_ms = float(row["latency_ms"] or 0.0)
                quality = float(row["quality"] or 0.0)
            except ValueError as exc:
                raise ValueError(
                    f"{where}: non-numeric latency/quality for {sample_id}"
                ) from exc
            if not np.isfinite(latency_ms) or latency_ms < 0.0:
                raise ValueError(f"{where}: invalid latency {latency_ms} for {sample_id}")
            if not np.isfinite(quality) or not 0.0 <= quality <= 1.0:
                raise ValueError(f"{where}: quality out of [0, 1] for {sample_id}")

            if available:
                vector = _parse_probabilities(row, where, sample_id)
                pred_label = (row["pred_label"] or "").strip()
                if pred_label != DATASET_LABELS[int(np.argmax(vector))]:
                    raise ValueError(
                        f"{where}: pred_label {pred_label!r} does not match argmax "
                        f"for {sample_id}"
                    )
                if has_confidence and (row["confidence"] or "").strip():
                    confidence = float(row["confidence"])
                else:
                    # Shared contract: native probability of the predicted label.
                    # ``quality`` carries known_mass, so this is max(probabilities)
                    # for pure seven-class backends and known_mass * max otherwise.
                    confidence = float(quality * np.max(vector))
                if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                    raise ValueError(
                        f"{where}: confidence out of [0, 1] for {sample_id}"
                    )
            else:
                vector = None
                confidence = 0.0
                pred_label = UNCERTAIN_LABEL
                if (row["pred_label"] or "").strip() not in ("", UNCERTAIN_LABEL):
                    raise ValueError(
                        f"{where}: unavailable row {sample_id} must not carry a "
                        "class label"
                    )

            rows.append(
                PredictionRow(
                    sample_id=sample_id,
                    split=split,
                    y_true=y_true,
                    available=available,
                    probabilities=vector,
                    confidence=confidence,
                    pred_label=pred_label,
                    latency_ms=latency_ms,
                    quality=quality,
                )
            )
    if not rows:
        raise ValueError(f"{path}: no prediction rows")
    return rows


def align_predictions(
    acoustic: list[PredictionRow],
    text: list[PredictionRow],
    split: str | None = None,
) -> list[dict]:
    """Join two prediction lists one-to-one on ``sample_id``.

    ``split`` filters both sides before joining. The joined rows are sorted by
    ``sample_id``. ``y_true`` and ``split`` must agree, and any ID present on
    only one side is an error (no silent dropping of hard samples).
    """
    acoustic_by_id = {row.sample_id: row for row in acoustic}
    text_by_id = {row.sample_id: row for row in text}
    if len(acoustic_by_id) != len(acoustic) or len(text_by_id) != len(text):
        raise ValueError("duplicate sample_id in predictions")

    if split is not None:
        acoustic_ids = {sid for sid, row in acoustic_by_id.items() if row.split == split}
        text_ids = {sid for sid, row in text_by_id.items() if row.split == split}
    else:
        acoustic_ids = set(acoustic_by_id)
        text_ids = set(text_by_id)

    only_acoustic = sorted(acoustic_ids - text_ids)
    only_text = sorted(text_ids - acoustic_ids)
    if only_acoustic or only_text:
        raise ValueError(
            "prediction files are not aligned on sample_id: "
            f"{len(only_acoustic)} acoustic-only (e.g. {only_acoustic[:3]}), "
            f"{len(only_text)} text-only (e.g. {only_text[:3]})"
        )

    joined = []
    for sample_id in sorted(acoustic_ids):
        left = acoustic_by_id[sample_id]
        right = text_by_id[sample_id]
        if left.y_true != right.y_true:
            raise ValueError(
                f"y_true mismatch for {sample_id}: "
                f"acoustic={left.y_true!r} text={right.y_true!r}"
            )
        if left.split != right.split:
            raise ValueError(
                f"split mismatch for {sample_id}: "
                f"acoustic={left.split!r} text={right.split!r}"
            )
        joined.append(
            {
                "sample_id": sample_id,
                "split": left.split,
                "y_true": left.y_true,
                "acoustic": left,
                "text": right,
            }
        )
    if not joined:
        raise ValueError(f"no aligned predictions for split {split!r}")
    return joined


def _fused_result(
    acoustic: EmotionResult, text: EmotionResult, variant: str, params: dict
) -> EmotionResult:
    """Run one fusion variant on two branch results (without rejection)."""
    if variant in ("fixed_equal", "fixed_optimal"):
        alpha = 0.5 if variant == "fixed_equal" else float(params["fixed_alpha"])
        fused = static_fusion.fuse_emotions(acoustic, text, alpha=alpha)
    elif variant in ("adaptive", REJECTED_VARIANT):
        fused = adaptive_fusion.fuse_emotions(acoustic, text)
    else:
        raise ValueError(f"unknown fusion variant: {variant}")

    latency_ms = acoustic.latency_ms + text.latency_ms
    qualities = [r.quality for r in (acoustic, text) if r.available]
    quality = min(qualities) if qualities else 0.0
    result = EmotionResult(
        probabilities=fused.probabilities,
        label=UNCERTAIN_LABEL if fused.is_uncertain else fused.label,
        confidence=0.0 if fused.is_uncertain else fused.confidence,
        latency_ms=latency_ms,
        available=fused.probabilities is not None,
        quality=quality,
    )
    if variant == REJECTED_VARIANT and should_reject(
        fused,
        confidence_threshold=params.get("rejection_threshold"),
        conflict_threshold=params.get("conflict_threshold"),
    ):
        # The shared EmotionResult contract defines an unavailable result as
        # probabilities=None with label="uncertain". The rejected distribution
        # stays on the FusionResult for selective-prediction analysis; the
        # EmotionResult only carries the rejection state.
        result = EmotionResult(
            probabilities=None,
            label=UNCERTAIN_LABEL,
            confidence=0.0,
            latency_ms=latency_ms,
            available=False,
            quality=quality,
        )
    return result


def _variant_result(row: dict, variant: str, params: dict) -> EmotionResult:
    """Compute one variant's result for one aligned row."""
    if variant == "acoustic":
        return row["acoustic"].to_result()
    if variant == "text":
        return row["text"].to_result()
    return _fused_result(
        row["acoustic"].to_result(), row["text"].to_result(), variant, params
    )


def evaluate_variant(
    rows: list[dict], variant: str, params: dict
) -> tuple[list[EmotionResult], dict]:
    """Score one variant on aligned rows with the shared SER metric contract."""
    results = [_variant_result(row, variant, params) for row in rows]
    records = [
        {"sample_id": row["sample_id"], "truth": row["y_true"], "result": result}
        for row, result in zip(rows, results, strict=True)
    ]
    metrics = compute_metrics(records)
    accepted = metrics["accepted_metrics"]
    full = metrics["full_set_metrics"]
    available = [record for record in records if record["result"].available]
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    if available:
        from sklearn.metrics import confusion_matrix

        matrix = confusion_matrix(
            [record["truth"] for record in available],
            [record["result"].label for record in available],
            labels=list(DATASET_LABELS),
        )
    rejected = metrics["rejected_by_true_class"]
    full["per_class_support"] = {
        label: int(matrix[i].sum()) + rejected[label]
        for i, label in enumerate(DATASET_LABELS)
    }
    metrics["labels"] = list(DATASET_LABELS)
    metrics["confusion_matrix"] = matrix.tolist()
    metrics["full_accuracy"] = full["accuracy"]
    metrics["full_macro_f1"] = full["macro_f1"]
    metrics["accepted_accuracy"] = None if accepted is None else accepted["accuracy"]
    metrics["accepted_macro_f1"] = None if accepted is None else accepted["macro_f1"]
    metrics["scoring"] = SCORING_RULES
    return results, metrics


def _selection_key(metrics: dict) -> tuple:
    """Rank a validation setting: full-set Macro-F1, accuracy, then coverage."""
    full = metrics["full_set_metrics"]
    return (
        float(full["macro_f1"]),
        float(full["accuracy"]),
        float(metrics["coverage"]),
    )


def select_parameters(rows: list[dict]) -> dict:
    """Search fixed alpha and rejection thresholds on validation rows only."""
    alpha_scan = []
    best_alpha = 0.5
    best_key = None
    for alpha in ALPHA_GRID:
        params = {"fixed_alpha": alpha}
        _, metrics = evaluate_variant(rows, "fixed_optimal", params)
        key = _selection_key(metrics)
        alpha_scan.append(
            {
                "alpha": alpha,
                "full_macro_f1": metrics["full_macro_f1"],
                "full_accuracy": metrics["full_accuracy"],
            }
        )
        if best_key is None or key > best_key:
            best_key = key
            best_alpha = alpha

    # Candidate rejection thresholds are quantiles of the validation adaptive
    # fusion outputs. ``None`` is evaluated first so ties keep no rejection.
    base_params = {"fixed_alpha": best_alpha}
    confidences = []
    conflicts = []
    for row in rows:
        fused = adaptive_fusion.fuse_emotions(
            row["acoustic"].to_result(), row["text"].to_result()
        )
        if fused.probabilities is None:
            continue
        confidences.append(fused.confidence)
        conflicts.append(fused.conflict_score)

    candidates = [(None, None)]
    for quantile in THRESHOLD_QUANTILES:
        if quantile is None:
            continue
        if confidences:
            candidates.append((float(np.quantile(confidences, quantile)), None))
        if conflicts:
            candidates.append((None, float(np.quantile(conflicts, quantile))))

    best_rejection = {"rejection_threshold": None, "conflict_threshold": None}
    best_key = None
    for confidence_threshold, conflict_threshold in candidates:
        params = {
            "fixed_alpha": best_alpha,
            "rejection_threshold": confidence_threshold,
            "conflict_threshold": conflict_threshold,
        }
        _, metrics = evaluate_variant(rows, REJECTED_VARIANT, params)
        key = _selection_key(metrics)
        if best_key is None or key > best_key:
            best_key = key
            best_rejection = {
                "rejection_threshold": confidence_threshold,
                "conflict_threshold": conflict_threshold,
            }

    return {
        "fixed_alpha": best_alpha,
        "rejection_threshold": best_rejection["rejection_threshold"],
        "conflict_threshold": best_rejection["conflict_threshold"],
        "rejection_variant": REJECTED_VARIANT,
        "selected_on": "validation",
        "alpha_scan": alpha_scan,
    }


def evaluate(
    *,
    acoustic_path: Path,
    text_path: Path,
    split: str = "test",
    params: dict | None = None,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Evaluate every fusion variant on one split and write metrics/predictions."""
    acoustic = read_predictions(acoustic_path)
    text = read_predictions(text_path)
    rows = align_predictions(acoustic, text, split=split)

    params = dict(params or {})
    params.setdefault("fixed_alpha", 0.5)
    params.setdefault("rejection_threshold", None)
    params.setdefault("conflict_threshold", None)
    fixed_alpha = float(params["fixed_alpha"])
    if not np.isfinite(fixed_alpha) or not 0.0 <= fixed_alpha <= 1.0:
        raise ValueError(f"fixed_alpha must be in [0, 1], got {params['fixed_alpha']!r}")
    confidence_threshold = params["rejection_threshold"]
    if confidence_threshold is not None:
        value = float(confidence_threshold)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"rejection_threshold must be in [0, 1], got {value!r}")
        params["rejection_threshold"] = value
    conflict_threshold = params["conflict_threshold"]
    if conflict_threshold is not None:
        value = float(conflict_threshold)
        if not np.isfinite(value) or not 0.0 <= value <= JS_MAX:
            raise ValueError(
                f"conflict_threshold must be in [0, ln 2], got {value!r}"
            )
        params["conflict_threshold"] = value
    params["fixed_alpha"] = fixed_alpha

    variants = list(CORE_VARIANTS)
    if params["rejection_threshold"] is not None or params["conflict_threshold"] is not None:
        variants.append(REJECTED_VARIANT)

    summary = {
        "split": split,
        "acoustic_source": str(acoustic_path),
        "text_source": str(text_path),
        "total": len(rows),
        "labels": list(DATASET_LABELS),
        "params": {
            "fixed_alpha": fixed_alpha,
            "rejection_threshold": params["rejection_threshold"],
            "conflict_threshold": params["conflict_threshold"],
            "rejection_variant": REJECTED_VARIANT,
        },
        "variants": {},
    }

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        results, metrics = evaluate_variant(rows, variant, params)
        summary["variants"][variant] = metrics
        if variant == "adaptive":
            _write_predictions(
                rows, results, variant, results_dir / f"fusion_{split}_predictions.csv"
            )
            _save_confusion(
                metrics["confusion_matrix"],
                results_dir / f"fusion_{split}_confusion.png",
            )

    (results_dir / f"fusion_{split}_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _write_predictions(rows, results, variant, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sample_id",
                "split",
                "y_true",
                "variant",
                "available",
                *PROBABILITY_COLUMNS,
                "pred_label",
                "latency_ms",
                "quality",
            ]
        )
        for row, result in zip(rows, results, strict=True):
            probabilities = (
                result.probabilities.tolist()
                if result.available and result.probabilities is not None
                else [""] * len(DATASET_LABELS)
            )
            writer.writerow(
                [
                    row["sample_id"],
                    row["split"],
                    row["y_true"],
                    variant,
                    str(result.available),
                    *probabilities,
                    result.label,
                    f"{result.latency_ms:.3f}",
                    f"{result.quality:.6f}",
                ]
            )


def _save_confusion(matrix, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay(
        np.asarray(matrix), display_labels=list(DATASET_LABELS)
    )
    display.plot(xticks_rotation=45, cmap="Blues", values_format="d")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic", type=Path, required=True,
                        help="acoustic predictions CSV (contract format)")
    parser.add_argument("--text", type=Path, required=True,
                        help="text predictions CSV (contract format)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--params", type=Path,
                        help="JSON file with fixed_alpha / rejection_threshold / "
                             "conflict_threshold")
    parser.add_argument("--select", action="store_true",
                        help="search fixed alpha and rejection thresholds on the "
                             "validation CSVs and write --params")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    if args.select:
        if args.params is None:
            parser.error("--select requires --params to write the selected values")
        acoustic = read_predictions(args.acoustic)
        text = read_predictions(args.text)
        rows = align_predictions(acoustic, text, split="val")
        selected = select_parameters(rows)
        args.params.parent.mkdir(parents=True, exist_ok=True)
        args.params.write_text(
            json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(selected, ensure_ascii=False, indent=2))
        return

    params = None
    if args.params is not None:
        params = json.loads(args.params.read_text(encoding="utf-8"))
    summary = evaluate(
        acoustic_path=args.acoustic,
        text_path=args.text,
        split=args.split,
        params=params,
        results_dir=args.results_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
