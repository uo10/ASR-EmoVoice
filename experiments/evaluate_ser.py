"""Evaluate a SER backend on one split and export contract-format predictions. Owner: B.

Usage:
    python experiments/evaluate_ser.py --backend emotion2vec --split test
    python experiments/evaluate_ser.py --backend emotion2vec --split test --limit 50
    python experiments/evaluate_ser.py --backend traditional --model mfcc_svm

Outputs (under experiments/results/):
    emotion2vec_<split>_metrics.json
    traditional_<model>_<split>_metrics.json
    <tag>_confusion.png
    <tag>_predictions.csv  (14 columns, same schema as training)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from core.schemas import DATASET_LABELS, UNCERTAIN_LABEL

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
MODELS_DIR = PROJECT_ROOT / "models"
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
]


def load_split(split: str) -> dict[str, np.ndarray]:
    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    mask = data["split"] == split
    return {key: value[mask] for key, value in data.items()}


def predict_emotion2vec(audio_path: str):
    from audio.preprocessing import preprocess
    from acoustic.pretrained_ser import predict_acoustic

    return predict_acoustic(preprocess(str(PROJECT_ROOT / audio_path)))


def predict_traditional(audio_path: str, model_name: str):
    import joblib

    from audio.feature_extraction import extract_features
    from audio.preprocessing import preprocess
    from core.schemas import AudioSample, EmotionResult

    bundle = joblib.load(MODELS_DIR / f"acoustic_{model_name}.joblib")
    start, stop = bundle["feature_slice"]
    features = extract_features(preprocess(str(PROJECT_ROOT / audio_path)))[start:stop]

    started = time.perf_counter()
    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(features.reshape(1, -1))[0]
    latency_ms = (time.perf_counter() - started) * 1000.0

    index = {label: position for position, label in enumerate(bundle["labels"])}
    aligned = np.zeros(len(DATASET_LABELS), dtype=np.float64)
    for column, class_name in enumerate(bundle["classes"]):
        aligned[index[class_name]] = probabilities[column]
    label = DATASET_LABELS[int(np.argmax(aligned))]
    return EmotionResult(
        probabilities=aligned,
        label=label,
        confidence=float(np.max(aligned)),
        latency_ms=latency_ms,
        available=True,
        quality=1.0,
    )


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, labels=list(DATASET_LABELS))
    display = ConfusionMatrixDisplay(matrix, display_labels=list(DATASET_LABELS))
    display.plot(xticks_rotation=45, cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


SCORING_RULES = {
    "accepted_metrics": "computed on accepted samples only (result.available is True)",
    "full_set_metrics": (
        "computed on every sample: each rejection counts as an error in accuracy "
        "and as a false negative for its true class (never a false positive) in f1"
    ),
}


def full_set_scores(
    truths: np.ndarray, predictions: np.ndarray
) -> dict[str, object]:
    """Score every sample, treating rejected predictions as errors.

    Rejected samples keep the ``uncertain`` placeholder. Manual precision,
    recall and F1 keep them inside the per-class denominators: they become
    false negatives for their true class without inflating any class's
    false-positive count.
    """
    labels = list(DATASET_LABELS)
    per_class_f1: dict[str, float] = {}
    weighted_sum = 0.0
    for label in labels:
        true_positive = int(np.sum((truths == label) & (predictions == label)))
        false_positive = int(np.sum((truths != label) & (predictions == label)))
        false_negative = int(np.sum((truths == label) & (predictions != label)))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class_f1[label] = float(f1)
        weighted_sum += f1 * int(np.sum(truths == label))

    return {
        "accuracy": float(np.mean(truths == predictions)),
        "macro_f1": float(np.mean([per_class_f1[label] for label in labels])),
        "weighted_f1": float(weighted_sum / max(len(truths), 1)),
        "per_class_f1": per_class_f1,
    }


def compute_metrics(rows: list[dict[str, object]]) -> dict[str, object]:
    """Return accepted-only and full-set metric groups for one evaluation run.

    ``accepted_metrics`` is ``None`` when every sample was rejected;
    ``full_set_metrics`` always exists because every sample is scored.
    """
    available_rows = [row for row in rows if row["result"].available]
    total = len(rows)
    accepted_count = len(available_rows)

    metrics: dict[str, object] = {
        "total": total,
        "available": accepted_count,
        "rejected": total - accepted_count,
        "coverage": accepted_count / max(total, 1),
    }

    if accepted_count:
        y_true = np.array([row["truth"] for row in available_rows])
        y_pred = np.array([row["result"].label for row in available_rows])
        metrics["accepted_metrics"] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    labels=list(DATASET_LABELS),
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    labels=list(DATASET_LABELS),
                    zero_division=0,
                )
            ),
            "per_class_f1": {
                label: float(score)
                for label, score in zip(
                    DATASET_LABELS,
                    f1_score(
                        y_true,
                        y_pred,
                        average=None,
                        labels=list(DATASET_LABELS),
                        zero_division=0,
                    ),
                )
            },
            "per_class_support": {
                label: int(np.sum(y_true == label)) for label in DATASET_LABELS
            },
        }
    else:
        metrics["accepted_metrics"] = None

    y_true_full = np.array([row["truth"] for row in rows], dtype=object)
    y_pred_full = np.array(
        [
            row["result"].label if row["result"].available else UNCERTAIN_LABEL
            for row in rows
        ],
        dtype=object,
    )
    metrics["full_set_metrics"] = full_set_scores(y_true_full, y_pred_full)
    metrics["rejected_by_true_class"] = {
        label: int(np.sum((y_true_full == label) & (y_pred_full == UNCERTAIN_LABEL)))
        for label in DATASET_LABELS
    }
    metrics["scoring"] = SCORING_RULES

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SER backend on one split")
    parser.add_argument(
        "--backend",
        choices=["emotion2vec", "traditional"],
        required=True,
        help="which backend to evaluate",
    )
    parser.add_argument(
        "--model",
        default="mfcc_svm",
        help="traditional model name, used only with --backend traditional",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="evaluate only the first N rows; 0 means the whole split",
    )
    args = parser.parse_args()

    data = load_split(args.split)
    sample_ids = data["sample_id"]
    audio_paths = data["audio_path"]
    emotions = data["emotion"]
    if args.limit > 0:
        sample_ids = sample_ids[: args.limit]
        audio_paths = audio_paths[: args.limit]
        emotions = emotions[: args.limit]

    total = len(sample_ids)
    print(f"evaluating {args.backend} on {args.split}: {total} samples", flush=True)

    rows: list[dict[str, object]] = []
    started = time.time()
    for position, (sample_id, audio_path, truth) in enumerate(
        zip(sample_ids, audio_paths, emotions), 1
    ):
        if args.backend == "emotion2vec":
            result = predict_emotion2vec(audio_path)
        else:
            result = predict_traditional(audio_path, args.model)

        rows.append(
            {
                "sample_id": sample_id,
                "truth": truth,
                "result": result,
            }
        )

        if position % 50 == 0 or position == total:
            elapsed = time.time() - started
            rate = position / elapsed
            eta = (total - position) / rate if rate > 0 else 0.0
            print(
                f"  {position}/{total} | {rate:.2f} samples/s | eta {eta / 60:.1f} min",
                flush=True,
            )

    available_rows = [row for row in rows if row["result"].available]
    y_true = np.array([row["truth"] for row in available_rows])
    y_pred = np.array([row["result"].label for row in available_rows])
    metrics = compute_metrics(rows)

    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    tag_parts = [args.backend]
    if args.backend == "traditional":
        tag_parts.append(args.model)
    tag_parts.append(args.split)
    if args.limit > 0:
        tag_parts.append(f"limit{args.limit}")
    tag = "_".join(tag_parts)

    summary = {
        "backend": args.backend,
        "model": args.model if args.backend == "traditional" else "emotion2vec_plus_large",
        "split": args.split,
        **metrics,
    }
    (results_dir / f"{tag}_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if len(available_rows):
        save_confusion(y_true, y_pred, results_dir / f"{tag}_confusion.png")

    with (results_dir / f"{tag}_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTION_COLUMNS)
        for row in rows:
            result = row["result"]
            if result.available and result.probabilities is not None:
                probability_cells = [f"{value:.6f}" for value in result.probabilities]
            else:
                probability_cells = [""] * len(DATASET_LABELS)
            writer.writerow(
                [
                    row["sample_id"],
                    args.split,
                    row["truth"],
                    str(result.available),
                    *probability_cells,
                    result.label,
                    f"{result.latency_ms:.3f}",
                    f"{result.quality:.6f}",
                ]
            )

    print("\n===== summary =====", flush=True)
    print(
        f"total: {total} | available: {len(available_rows)} | "
        f"coverage: {metrics['coverage']:.4f}"
    )
    accepted = metrics["accepted_metrics"]
    if accepted is not None:
        print(
            f"accepted-only: Acc {accepted['accuracy']:.4f} | "
            f"Macro-F1 {accepted['macro_f1']:.4f}"
        )
    full = metrics["full_set_metrics"]
    print(
        f"full-set: Acc {full['accuracy']:.4f} | "
        f"Macro-F1 {full['macro_f1']:.4f} "
        f"(rejected samples counted as errors)"
    )
    print(f"outputs: {results_dir / tag}_*", flush=True)


if __name__ == "__main__":
    main()
