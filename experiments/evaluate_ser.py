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

from core.schemas import DATASET_LABELS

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
    coverage = len(available_rows) / max(total, 1)
    y_true = np.array([row["truth"] for row in available_rows])
    y_pred = np.array([row["result"].label for row in available_rows])

    if len(available_rows):
        metrics = {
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
        }
    else:
        metrics = {}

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
        "total": total,
        "available": len(available_rows),
        "rejected": total - len(available_rows),
        "coverage": coverage,
        "accepted_metrics": metrics,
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
    print(f"total: {total} | available: {len(available_rows)} | coverage: {coverage:.4f}")
    if metrics:
        print(
            f"accepted-only: Acc {metrics['accuracy']:.4f} | "
            f"Macro-F1 {metrics['macro_f1']:.4f}"
        )
    print(f"outputs: {results_dir / tag}_*", flush=True)


if __name__ == "__main__":
    main()
