"""emotion2vec+ zero-shot evaluation on both 9:1 protocols. Owner: B.

The pretrained checkpoint is used as-is (no training). Rejected samples
(top label outside the shared seven classes) are reported as unavailable and
excluded from the accepted-only metrics, with coverage reported separately.

Reuse: the strict test set is identical to the old test split, so the existing
experiments/results/emotion2vec_test_predictions.csv is reused when its sample
ids match. The random test set is inferred fresh.

Outputs
    experiments/results/redivide/zeroshot/<protocol>/metrics.json
    experiments/results/redivide/zeroshot/<protocol>/confusion.png
    experiments/results/redivide/zeroshot/<protocol>/predictions.csv
    experiments/results/redivide/zeroshot/summary.json

Usage
    python scripts/redivide_zeroshot.py
    python scripts/redivide_zeroshot.py --protocols random_9to1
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

from sklearn.metrics import confusion_matrix, f1_score

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
SPLIT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/zeroshot"
REUSE = {
    "strict_9to1": [PROJECT_ROOT / "experiments/results/emotion2vec_test_predictions.csv"],
}

COLUMNS = [
    "sample_id", "split", "y_true", "available",
    *[f"p_{label}" for label in DATASET_LABELS],
    "pred_label", "latency_ms", "quality",
]


def read_split(protocol: str) -> dict[str, list[str]]:
    path = SPLIT_DIR / f"{protocol}.csv"
    parts = {"train": [], "test": []}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            parts[row["split"]].append(row["sample_id"])
    return parts


def read_predictions(path: Path) -> list[dict] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def predictions_match(rows: list[dict], expected: set[str]) -> bool:
    return {row["sample_id"] for row in rows} == expected


def compute_metrics(rows: list[dict]) -> tuple[dict, float]:
    available = [row for row in rows if row["available"] == "True"]
    coverage = len(available) / max(len(rows), 1)
    if not available:
        return {}, coverage
    y_true = np.array([row["y_true"] for row in available])
    y_pred = np.array([row["pred_label"] for row in available])
    labels = list(DATASET_LABELS)
    f1 = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    recalls = {}
    for label in labels:
        support = int((y_true == label).sum())
        correct = int(((y_true == label) & (y_pred == label)).sum())
        recalls[label] = float(correct / support) if support else 0.0
    metrics = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class_f1": {label: float(score) for label, score in zip(labels, f1)},
        "per_class_recall": recalls,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    return metrics, coverage


def save_confusion(metrics: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(DATASET_LABELS)
    matrix = np.asarray(metrics["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = matrix[row, col]
            ax.text(col, row, str(value), ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def infer(protocol: str, test_ids: list[str], id_to_path: dict[str, str]) -> list[dict]:
    from audio.preprocessing import preprocess
    from acoustic.pretrained_ser import predict_acoustic

    rows: list[dict] = []
    started = time.time()
    for position, sid in enumerate(test_ids, 1):
        result = predict_acoustic(preprocess(str(PROJECT_ROOT / id_to_path[sid])))
        probabilities = (
            [f"{value:.6f}" for value in result.probabilities]
            if result.available and result.probabilities is not None
            else [""] * len(DATASET_LABELS)
        )
        rows.append({
            "sample_id": sid,
            "split": "test",
            "y_true": "",
            "available": str(result.available),
            "pred_label": result.label,
            "latency_ms": f"{result.latency_ms:.3f}",
            "quality": f"{result.quality:.6f}",
            "_probabilities": probabilities,
        })
        if position % 50 == 0 or position == len(test_ids):
            elapsed = time.time() - started
            print(f"  {position}/{len(test_ids)} | {position / elapsed:.2f} samples/s", flush=True)
    return rows


def write_predictions(path: Path, rows: list[dict], id_to_truth: dict[str, str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([
                row["sample_id"], row["split"], id_to_truth[row["sample_id"]],
                row["available"], *row["_probabilities"],
                row["pred_label"], row["latency_ms"], row["quality"],
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="emotion2vec+ zero-shot on both protocols")
    parser.add_argument("--protocols", nargs="+", default=["random_9to1", "strict_9to1"])
    args = parser.parse_args()

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    ids = data["sample_id"].astype(str)
    id_to_path = {sid: path for sid, path in zip(ids, data["audio_path"].astype(str))}
    id_to_truth = {sid: truth for sid, truth in zip(ids, data["emotion"].astype(str))}

    summary = []
    for protocol in args.protocols:
        parts = read_split(protocol)
        test_ids = sorted(parts["test"])
        expected = set(test_ids)
        out_dir = OUT_DIR / protocol
        out_dir.mkdir(parents=True, exist_ok=True)

        rows = None
        for candidate in [out_dir / "predictions.csv", *REUSE.get(protocol, [])]:
            loaded = read_predictions(candidate)
            if loaded and predictions_match(loaded, expected):
                print(f"[{protocol}] reusing {candidate}", flush=True)
                rows = loaded
                break

        if rows is None:
            print(f"[{protocol}] running inference on {len(test_ids)} samples", flush=True)
            raw = infer(protocol, test_ids, id_to_path)
            rows = [{
                "sample_id": row["sample_id"],
                "split": "test",
                "y_true": id_to_truth[row["sample_id"]],
                "available": row["available"],
                "pred_label": row["pred_label"],
                "latency_ms": row["latency_ms"],
                "quality": row["quality"],
                "_probabilities": row["_probabilities"],
            } for row in raw]
            write_predictions(out_dir / "predictions.csv", rows, id_to_truth)
        else:
            for row in rows:
                row["_probabilities"] = [
                    row[f"p_{label}"] for label in DATASET_LABELS
                ]
                row["y_true"] = id_to_truth[row["sample_id"]]

        metrics, coverage = compute_metrics(rows)
        report = {
            "protocol": protocol,
            "model": "emotion2vec_plus_large zero-shot",
            "test_size": len(rows),
            "available": int(sum(row["available"] == "True" for row in rows)),
            "coverage": coverage,
            "accepted_metrics": metrics,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if metrics:
            save_confusion(metrics, f"{protocol} | emotion2vec+ zero-shot", out_dir / "confusion.png")
        summary.append({
            "protocol": protocol,
            "model": "emotion2vec_plus_large_zero_shot",
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "coverage": coverage,
            "test_size": len(rows),
        })
        print(
            f"[{protocol}] Acc {metrics.get('accuracy', float('nan')):.4f} | "
            f"Macro-F1 {metrics.get('macro_f1', float('nan')):.4f} | coverage {coverage:.4f}",
            flush=True,
        )

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
