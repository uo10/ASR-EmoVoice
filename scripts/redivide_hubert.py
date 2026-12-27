"""Frozen HuBERT Base features + SVM on both 9:1 protocols. Owner: B.

The classifier recipe is identical to ``redivide_traditional.py``
(StandardScaler + RBF SVM, C=1.0, class_weight='balanced') so the only change
is the feature front end: 768-dim mean-pooled HuBERT Base instead of the
89-dim handcrafted set.

Outputs
    experiments/results/redivide/hubert/<protocol>/hubert_svm_metrics.json
    experiments/results/redivide/hubert/<protocol>/hubert_svm_confusion.png
    experiments/results/redivide/hubert/<protocol>/hubert_svm_predictions.csv
    experiments/results/redivide/hubert/summary.json

Usage
    python scripts/redivide_hubert.py
    python scripts/redivide_hubert.py --features data/processed/hubert_base_features_smoke.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
HUBERT_PATH = PROJECT_ROOT / "data/processed/hubert_base_features.npz"
SPLIT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/hubert"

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


def load_split(protocol: str) -> dict[str, set[str]]:
    path = SPLIT_DIR / f"{protocol}.csv"
    parts: dict[str, set[str]] = {"train": set(), "test": set()}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            split = row["split"]
            if split in parts:
                parts[split].add(row["sample_id"])
    return parts


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=False, random_state=42)),
    ])


def ordered_probabilities(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    classes = list(pipeline.named_steps["clf"].classes_)
    order = [classes.index(label) for label in DATASET_LABELS]
    scores = np.asarray(pipeline.decision_function(X))[:, order]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(DATASET_LABELS)
    f1 = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_recall = {}
    for label in labels:
        support = int((y_true == label).sum())
        correct = int(((y_true == label) & (y_pred == label)).sum())
        per_class_recall[label] = float(correct / support) if support else 0.0
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class_f1": {label: float(score) for label, score in zip(labels, f1)},
        "per_class_recall": per_class_recall,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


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


def write_predictions(path: Path, ids, y_true, proba, y_pred, elapsed_ms) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTION_COLUMNS)
        for sid, truth, row, pred in zip(ids, y_true, proba, y_pred):
            writer.writerow([
                sid, "test", truth, "True",
                *[f"{value:.6f}" for value in row],
                pred, f"{elapsed_ms:.3f}", "1.0",
            ])


def load_hubert_features(path: Path, expected_ids: np.ndarray) -> np.ndarray:
    """Load frozen features and align them to ``expected_ids`` with validation."""
    if not path.exists():
        raise SystemExit(
            f"HuBERT features not found: {path}\n"
            "Run scripts/hubert_extract_features.py first, or pass --features "
            "<file> (a --limit smoke run writes hubert_base_features_smoke.npz)."
        )

    hubert = dict(np.load(path, allow_pickle=False))
    h_ids = [str(sid) for sid in hubert["sample_id"]]
    expected = [str(sid) for sid in expected_ids]
    index = {sid: position for position, sid in enumerate(h_ids)}
    if len(index) != len(h_ids):
        duplicates = [sid for sid, count in Counter(h_ids).items() if count > 1]
        raise SystemExit(
            f"{path} has {len(h_ids) - len(index)} duplicate sample_id rows, "
            f"e.g. {sorted(duplicates)[:5]}"
        )

    missing = [sid for sid in expected if sid not in index]
    if missing:
        raise SystemExit(
            f"{path} covers {len(index)} samples and is missing "
            f"{len(missing)} of {len(expected)} expected sample_ids, "
            f"e.g. {missing[:5]}"
        )

    aligned = np.array([index[sid] for sid in expected])
    return hubert["X"][aligned].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="HuBERT Base features + SVM on both protocols")
    parser.add_argument("--protocols", nargs="+", default=["random_9to1", "strict_9to1"])
    parser.add_argument(
        "--features",
        default=str(HUBERT_PATH),
        help="frozen HuBERT feature file (default: data/processed/hubert_base_features.npz)",
    )
    args = parser.parse_args()

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    ids = data["sample_id"].astype(str)
    X_all = load_hubert_features(Path(args.features), ids)
    y_all = data["emotion"].astype(str)
    position_of = {sid: position for position, sid in enumerate(ids)}

    summary: list[dict] = []
    for protocol in args.protocols:
        parts = load_split(protocol)
        train_idx = np.array([position_of[sid] for sid in sorted(parts["train"])])
        test_idx = np.array([position_of[sid] for sid in sorted(parts["test"])])
        out_dir = OUT_DIR / protocol
        out_dir.mkdir(parents=True, exist_ok=True)

        pipeline = build_pipeline()
        started = time.time()
        pipeline.fit(X_all[train_idx], y_all[train_idx])
        fit_seconds = time.time() - started

        begin = time.perf_counter()
        proba = ordered_probabilities(pipeline, X_all[test_idx])
        predict_ms = (time.perf_counter() - begin) * 1000.0
        # Keep label consistent with the contract: label = argmax(probabilities),
        # ties resolved by DATASET_LABELS order (numpy.argmax keeps the first).
        y_pred = np.array([DATASET_LABELS[int(index)] for index in proba.argmax(axis=1)])
        metrics = compute_metrics(y_all[test_idx], y_pred)
        per_sample_ms = predict_ms / max(len(test_idx), 1)

        report = {
            "protocol": protocol,
            "model": "hubert_svm",
            "description": "768-dim frozen HuBERT Base + SVM",
            "feature_dim": int(X_all.shape[1]),
            "frozen_params": {"C": 1.0, "kernel": "rbf"},
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "fit_seconds": round(fit_seconds, 2),
            "test": metrics,
        }
        (out_dir / "hubert_svm_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        save_confusion(metrics, f"{protocol} | HuBERT Base + SVM", out_dir / "hubert_svm_confusion.png")
        write_predictions(
            out_dir / "hubert_svm_predictions.csv",
            ids[test_idx], y_all[test_idx], proba, y_pred, per_sample_ms,
        )
        print(
            f"[{protocol}] Acc {metrics['accuracy']:.4f} | Macro-F1 {metrics['macro_f1']:.4f}"
            f" | fit {fit_seconds:.1f}s",
            flush=True,
        )
        summary.append({
            "protocol": protocol,
            "model": "hubert_svm",
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
        })

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
