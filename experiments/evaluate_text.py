"""Evaluate single-turn MacBERT on an EmotionTalk split.

Usage:
    python experiments/evaluate_text.py --checkpoint models/macbert-base-emotion --split val
    python experiments/evaluate_text.py --split test --batch-size 8 --limit 50
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.schemas import DATASET_LABELS, NUM_CLASSES, EmotionResult  # noqa: E402
from experiments.evaluate_ser import compute_metrics  # noqa: E402
from scripts.prepare_emotiontalk import split_of  # noqa: E402
from semantic.macbert import DEFAULT_MODEL_DIR, MacBERTEmotion  # noqa: E402
from semantic.text_emotion import predict_text_batch  # noqa: E402

METADATA_PATH = PROJECT_ROOT / "data/processed/metadata.csv"
RESULTS_DIR = PROJECT_ROOT / "experiments/results"

PREDICTION_COLUMNS = [
    "sample_id",
    "split",
    "y_true",
    "available",
    *[f"p_{label}" for label in DATASET_LABELS],
    "pred_label",
    "latency_ms",
    "quality",
    "confidence",
]


def load_split(metadata: Path, split: str, limit: int = 0) -> list[dict[str, str]]:
    """Use the same IDs and sort order as prepare_emotiontalk and evaluate_ser."""
    rows = []
    seen = set()
    with metadata.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"sample_id", "split", "transcript", "emotion"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{metadata}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, 2):
            sample_id = row["sample_id"]
            if not sample_id or sample_id in seen:
                raise ValueError(
                    f"{metadata}:{line}: missing or duplicate sample_id {sample_id!r}"
                )
            seen.add(sample_id)
            group = sample_id.split("/", 1)[0]
            if row["split"] not in ("train", "val", "test") or (
                group.startswith("G")
                and group[1:].isdigit()
                and row["split"] != split_of(group)
            ):
                raise ValueError(f"{metadata}:{line}: invalid split for {sample_id}")
            if row["emotion"] not in DATASET_LABELS or row["transcript"] is None:
                raise ValueError(
                    f"{metadata}:{line}: invalid emotion or transcript for {sample_id}"
                )
            if row["split"] == split:
                rows.append(row)
    if not rows:
        raise ValueError(f"{metadata}: no samples for split {split!r}")
    rows.sort(key=lambda row: row["sample_id"])
    return rows[:limit] if limit else rows


def classification_metrics(
    rows: list[dict[str, str]], results: list[EmotionResult]
) -> dict:
    """Use the SER scoring contract and keep rejected samples outside the 7x7 matrix."""
    records = [
        {"truth": row["emotion"], "result": result}
        for row, result in zip(rows, results, strict=True)
    ]
    metrics = compute_metrics(records)
    accepted = metrics["accepted_metrics"]
    full = metrics["full_set_metrics"]
    available = [record for record in records if record["result"].available]
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    if available:
        matrix = confusion_matrix(
            [r["truth"] for r in available],
            [r["result"].label for r in available],
            labels=list(DATASET_LABELS),
        )
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    rejected = metrics["rejected_by_true_class"]
    full["per_class_support"] = {
        label: int(support[i]) + rejected[label]
        for i, label in enumerate(DATASET_LABELS)
    }
    if accepted is not None:
        # Preserve the existing text evaluator's precision and recall fields.
        accepted["per_class_precision"] = {
            label: float(matrix[i, i] / max(predicted[i], 1))
            for i, label in enumerate(DATASET_LABELS)
        }
        accepted["per_class_recall"] = {
            label: float(matrix[i, i] / max(support[i], 1))
            for i, label in enumerate(DATASET_LABELS)
        }
    return {
        **metrics,
        "labels": list(DATASET_LABELS),
        "confusion_matrix": matrix.tolist(),
        "full_accuracy": full["accuracy"],
        "full_macro_f1": full["macro_f1"],
    }


def save_confusion(matrix: list[list[int]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    display = ConfusionMatrixDisplay(
        np.asarray(matrix), display_labels=list(DATASET_LABELS)
    )
    display.plot(xticks_rotation=45, cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_predictions(
    rows: list[dict[str, str]], results: list[EmotionResult], path: Path
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTION_COLUMNS)
        for row, result in zip(rows, results, strict=True):
            # Keep enough precision to pass validate_distribution after a CSV round trip.
            probabilities = (
                result.probabilities.tolist()
                if result.available
                else [""] * len(DATASET_LABELS)
            )
            writer.writerow(
                [
                    row["sample_id"],
                    row["split"],
                    row["emotion"],
                    str(result.available),
                    *probabilities,
                    result.label,
                    f"{result.latency_ms:.3f}",
                    f"{result.quality:.6f}",
                    result.confidence,
                ]
            )


def evaluate(
    *,
    split: str = "test",
    checkpoint: Path | None = None,
    metadata: Path = METADATA_PATH,
    batch_size: int = 8,
    limit: int = 0,
    results_dir: Path = RESULTS_DIR,
    device: str | None = None,
) -> dict:
    if batch_size < 1 or limit < 0:
        raise ValueError("batch_size must be positive and limit must be nonnegative")
    rows = load_split(metadata, split, limit)
    total = len(rows)
    checkpoint = checkpoint or Path(
        os.getenv("EMOVOICE_TEXT_EMOTION_MODEL_DIR") or DEFAULT_MODEL_DIR
    )
    backend = MacBERTEmotion(checkpoint, device=device)
    print(f"evaluating macbert on {split}: {total} samples", flush=True)

    results: list[EmotionResult] = []
    started = time.perf_counter()
    for start in range(0, total, batch_size):
        texts = [row["transcript"] for row in rows[start : start + batch_size]]
        results.extend(predict_text_batch(texts, backend=backend))
        position = len(results)
        if position // 50 != start // 50 or position == total:
            elapsed = time.perf_counter() - started
            rate = position / elapsed
            eta = (total - position) / rate
            print(
                f"  {position}/{total} | {rate:.2f} samples/s | eta {eta / 60:.1f} min",
                flush=True,
            )

    scores = classification_metrics(rows, results)
    available = scores["available"]
    inference_ms = sum(result.latency_ms for result in results if result.available)
    summary = {
        "backend": "macbert",
        "model": str(checkpoint),
        "split": split,
        "batch_size": batch_size,
        **scores,
        "inference_ms": inference_ms,
        "mean_latency_ms": inference_ms / available if available else 0.0,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"macbert_{split}"
    if limit:
        tag += f"_limit{limit}"

    save_confusion(scores["confusion_matrix"], results_dir / f"{tag}_confusion.png")
    save_predictions(rows, results, results_dir / f"{tag}_predictions.csv")
    (results_dir / f"{tag}_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n===== summary =====", flush=True)
    print(
        f"total: {total} | available: {available} | coverage: {available / total:.4f}"
    )
    metrics = scores["accepted_metrics"]
    if metrics:
        print(
            f"accepted-only: Acc {metrics['accuracy']:.4f} | "
            f"Macro-F1 {metrics['macro_f1']:.4f}"
        )
    print(
        f"full-set: Acc {scores['full_accuracy']:.4f} | Macro-F1 {scores['full_macro_f1']:.4f}"
    )
    print(
        f"inference: {inference_ms:.1f} ms | mean: {summary['mean_latency_ms']:.3f} ms"
    )
    print(f"outputs: {results_dir / tag}_*", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MacBERT on one EmotionTalk split"
    )
    parser.add_argument("--backend", default="macbert", choices=["macbert"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--checkpoint",
        "--model",
        "--model-dir",
        type=Path,
        help="local single-turn checkpoint directory "
        "(default: EMOVOICE_TEXT_EMOTION_MODEL_DIR or models/macbert-base-emotion)",
    )
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device", help="torch device, e.g. cpu or cuda:0 (default: auto)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="evaluate only the first N rows; 0 means the whole split",
    )
    parser.add_argument("--results-dir", "--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    if not args.metadata.is_file():
        parser.error(
            f"missing {args.metadata}; run scripts/prepare_emotiontalk.py --skip-extract"
        )
    evaluate(
        split=args.split,
        checkpoint=args.checkpoint,
        metadata=args.metadata,
        batch_size=args.batch_size,
        limit=args.limit,
        results_dir=args.results_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
