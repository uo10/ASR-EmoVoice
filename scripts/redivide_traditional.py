"""Re-run the three traditional acoustic models on both 9:1 protocols. Owner: B.

Frozen hyperparameters (selected on the old val split, never re-tuned here):
    78-dim MFCC + SVM (RBF, C=1.0, class_weight='balanced')
    89-dim full + SVM (same)
    89-dim full + RandomForest (n_estimators=200, class_weight='balanced_subsample')

SVC uses probability=False for speed; the exported probability columns are a
softmax over decision_function scores. Predictions are unchanged.

Outputs
    experiments/results/redivide/traditional/<protocol>/<model>_metrics.json
    experiments/results/redivide/traditional/<protocol>/<model>_confusion.png
    experiments/results/redivide/traditional/<protocol>/<model>_predictions.csv
    experiments/results/redivide/traditional/summary.json

Usage
    python scripts/redivide_traditional.py
    python scripts/redivide_traditional.py --protocols random_9to1 strict_9to1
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

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
SPLIT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/traditional"

CONFIGS = {
    "mfcc_svm": {"slice": (0, 78), "kind": "svm", "desc": "78-dim MFCC + SVM"},
    "full_svm": {"slice": (0, 89), "kind": "svm", "desc": "89-dim full + SVM"},
    "full_rf": {"slice": (0, 89), "kind": "rf", "desc": "89-dim full + RandomForest"},
}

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
    if not path.exists():
        raise FileNotFoundError(f"missing split file: {path}; run scripts/redivide_splits.py first")
    parts: dict[str, set[str]] = {"train": set(), "test": set()}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            parts[row["split"]].add(row["sample_id"])
    return parts


def build_pipeline(kind: str) -> Pipeline:
    if kind == "svm":
        classifier = SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=False,
            random_state=42,
        )
    else:
        classifier = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
    return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])


def ordered_probabilities(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Probability-like matrix in DATASET_LABELS order."""
    classes = list(pipeline.named_steps["clf"].classes_)
    order = [classes.index(label) for label in DATASET_LABELS]
    if getattr(pipeline.named_steps["clf"], "probability", True):
        raw = pipeline.predict_proba(X)
        return np.asarray(raw)[:, order]
    scores = np.asarray(pipeline.decision_function(X))
    scores = scores[:, order]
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


def run_protocol(protocol: str, data: dict, summary: list) -> None:
    parts = load_split(protocol)
    ids = data["sample_id"].astype(str)
    index = {sid: position for position, sid in enumerate(ids)}
    train_idx = np.array([index[sid] for sid in sorted(parts["train"])])
    test_idx = np.array([index[sid] for sid in sorted(parts["test"])])
    y = data["emotion"].astype(str)
    X_all = data["X"]

    out_dir = OUT_DIR / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== protocol {protocol}: train {len(train_idx)} / test {len(test_idx)} ===", flush=True)

    for name, config in CONFIGS.items():
        start, stop = config["slice"]
        X = X_all[:, start:stop].astype(np.float32)
        pipeline = build_pipeline(config["kind"])
        t0 = time.time()
        pipeline.fit(X[train_idx], y[train_idx])
        fit_seconds = time.time() - t0

        t1 = time.perf_counter()
        y_pred = pipeline.predict(X[test_idx])
        predict_ms = (time.perf_counter() - t1) * 1000.0
        proba = ordered_probabilities(pipeline, X[test_idx])
        metrics = compute_metrics(y[test_idx], y_pred)

        per_sample_ms = predict_ms / max(len(test_idx), 1)
        report = {
            "protocol": protocol,
            "model": name,
            "description": config["desc"],
            "feature_slice": list(config["slice"]),
            "frozen_params": {"C": 1.0} if config["kind"] == "svm" else {"n_estimators": 200},
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
            "fit_seconds": round(fit_seconds, 2),
            "test": metrics,
        }
        (out_dir / f"{name}_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        save_confusion(metrics, f"{protocol} | {config['desc']}", out_dir / f"{name}_confusion.png")
        write_predictions(
            out_dir / f"{name}_predictions.csv",
            ids[test_idx], y[test_idx], proba, y_pred, per_sample_ms,
        )
        print(
            f"  {name:<10} Acc {metrics['accuracy']:.4f} | Macro-F1 {metrics['macro_f1']:.4f}"
            f" | fit {fit_seconds:.1f}s",
            flush=True,
        )
        summary.append({
            "protocol": protocol,
            "model": name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Traditional models on both re-split protocols")
    parser.add_argument("--protocols", nargs="+", default=["random_9to1", "strict_9to1"])
    args = parser.parse_args()

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    summary: list[dict] = []
    for protocol in args.protocols:
        run_protocol(protocol, data, summary)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 68)
    print(f"{'protocol':<14}{'model':<12}{'Acc':>8}{'MacroF1':>10}")
    print("-" * 68)
    for row in summary:
        print(f"{row['protocol']:<14}{row['model']:<12}{row['accuracy']:>8.4f}{row['macro_f1']:>10.4f}")


if __name__ == "__main__":
    main()
