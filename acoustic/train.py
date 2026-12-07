"""Traditional acoustic model training and evaluation. Owner: B.

Usage:
    python acoustic/train.py                         # train all three models
    python acoustic/train.py --models mfcc_svm,full_svm
    python acoustic/train.py --limit 2000            # small smoke run

Input:  data/processed/features.npz
Output: models/acoustic_<name>.joblib
        experiments/results/acoustic_<name>_metrics.json
        experiments/results/acoustic_<name>_confusion.png
        experiments/results/acoustic_<name>_test_predictions.csv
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

from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.schemas import DATASET_LABELS, NUM_CLASSES

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "experiments/results"

MFCC_DIM = 78

CONFIGS = {
    "mfcc_svm": {
        "feature_slice": (0, MFCC_DIM),
        "kind": "svm",
        "desc": "78-dim MFCC/delta/delta-delta + SVM",
    },
    "full_svm": {
        "feature_slice": (0, 89),
        "kind": "svm",
        "desc": "89-dim full features + SVM",
    },
    "full_rf": {
        "feature_slice": (0, 89),
        "kind": "rf",
        "desc": "89-dim full features + random forest",
    },
}

SVM_GRID = [{"clf__C": c} for c in (0.1, 1.0, 10.0)]
RF_GRID = [{"clf__n_estimators": n} for n in (200, 400)]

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


def resolve_labels(y: np.ndarray) -> list[str]:
    """Validate dataset labels against the shared seven-class contract."""
    present = set(np.unique(y).tolist())
    unknown = present - set(DATASET_LABELS)
    if unknown:
        raise ValueError(f"labels outside DATASET_LABELS: {sorted(unknown)}")

    missing = set(DATASET_LABELS) - present
    if missing:
        print(f"[warn] labels absent from the dataset: {sorted(missing)}", flush=True)

    labels = list(DATASET_LABELS)
    if len(labels) != NUM_CLASSES:
        raise RuntimeError(
            f"expected {NUM_CLASSES} labels, got {len(labels)}"
        )
    return labels


def build_pipeline(kind: str) -> Pipeline:
    if kind == "svm":
        classifier = SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )
    else:
        classifier = RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
    return Pipeline([("scaler", StandardScaler()), ("clf", classifier)])


def search_on_validation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    kind: str,
) -> tuple[float, Pipeline, dict]:
    grid = SVM_GRID if kind == "svm" else RF_GRID
    best_score = -1.0
    best_pipeline: Pipeline | None = None
    best_params: dict = {}

    for params in grid:
        pipeline = build_pipeline(kind).set_params(**params)
        start = time.time()
        pipeline.fit(X_train, y_train)
        score = f1_score(y_val, pipeline.predict(X_val), average="macro")
        print(
            f"    params {params} | val Macro-F1 {score:.4f} | "
            f"{time.time() - start:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score, best_pipeline, best_params = score, pipeline, params

    assert best_pipeline is not None
    return best_score, best_pipeline, best_params


def align_probabilities(
    raw_probabilities: np.ndarray,
    classes: list[str],
    labels: list[str],
) -> np.ndarray:
    """Reorder estimator probability columns to the shared label order."""
    aligned = np.zeros((raw_probabilities.shape[0], len(labels)), dtype=np.float64)
    index = {label: position for position, label in enumerate(labels)}
    for column, class_name in enumerate(classes):
        aligned[:, index[class_name]] = raw_probabilities[:, column]
    return aligned


def evaluate(
    pipeline: Pipeline, X: np.ndarray, y: np.ndarray, labels: list[str]
) -> tuple[np.ndarray, np.ndarray, dict, float]:
    start = time.perf_counter()
    predictions = pipeline.predict(X)
    raw_probabilities = pipeline.predict_proba(X)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    probabilities = align_probabilities(
        raw_probabilities, pipeline.classes_.tolist(), labels
    )
    per_sample_latency_ms = elapsed_ms / max(len(y), 1)

    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_f1": float(f1_score(y, predictions, average="macro")),
        "weighted_f1": float(f1_score(y, predictions, average="weighted")),
        "per_class_f1": {
            label: float(score)
            for label, score in zip(
                labels,
                f1_score(y, predictions, average=None, labels=labels),
            )
        },
    }
    return predictions, probabilities, metrics, per_sample_latency_ms


def save_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], path: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("    matplotlib unavailable, skipping confusion matrix image", flush=True)
        return

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display = ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(xticks_rotation=45, cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_predictions(
    path: Path,
    sample_ids: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
    latency_ms: float,
) -> None:
    """Write the shared 14-column prediction CSV used by fusion experiments."""
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(PREDICTION_COLUMNS)
        for sample_id, truth, proba, prediction in zip(
            sample_ids, y_true, probabilities, predictions
        ):
            writer.writerow(
                [
                    sample_id,
                    "test",
                    truth,
                    "True",
                    *[f"{value:.6f}" for value in proba],
                    prediction,
                    f"{latency_ms:.3f}",
                    "1.0",
                ]
            )


def train_one(
    name: str,
    data: dict[str, np.ndarray],
    labels: list[str],
    limit: int,
) -> dict:
    config = CONFIGS[name]
    start, stop = config["feature_slice"]
    X = data["X"][:, start:stop]
    y = data["emotion"]
    split = data["split"]

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    if limit > 0:
        train_mask = np.zeros_like(train_mask)
        train_mask[np.flatnonzero(split == "train")[:limit]] = True
        print(f"    [smoke] using the first {limit} training rows", flush=True)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    ids_test = data["sample_id"][test_mask]

    print(
        f"\n[{name}] {config['desc']} | features {start}-{stop} ({stop - start} dims) | "
        f"train {len(y_train)} / val {len(y_val)} / test {len(y_test)}",
        flush=True,
    )

    val_score, pipeline, best_params = search_on_validation(
        X_train, y_train, X_val, y_val, config["kind"]
    )

    test_predictions, test_probabilities, metrics, latency_ms = evaluate(
        pipeline, X_test, y_test, labels
    )
    print(
        f"    test: Acc {metrics['accuracy']:.4f} | "
        f"Macro-F1 {metrics['macro_f1']:.4f}",
        flush=True,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "pipeline": pipeline,
        "labels": labels,
        "classes": pipeline.classes_.tolist(),
        "feature_slice": [start, stop],
        "config": name,
        "val_macro_f1": val_score,
        "best_params": best_params,
    }
    dump(bundle, MODELS_DIR / f"acoustic_{name}.joblib")

    report = {
        "model": name,
        "description": config["desc"],
        "feature_slice": [start, stop],
        "labels": labels,
        "best_params": best_params,
        "val_macro_f1": val_score,
        "test": metrics,
    }
    (RESULTS_DIR / f"acoustic_{name}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_confusion(
        y_test, test_predictions, labels, RESULTS_DIR / f"acoustic_{name}_confusion.png"
    )
    write_predictions(
        RESULTS_DIR / f"acoustic_{name}_test_predictions.csv",
        ids_test,
        y_test,
        test_probabilities,
        test_predictions,
        latency_ms,
    )

    return {
        "model": name,
        "val_macro_f1": val_score,
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
    }


def run(models: list[str], limit: int = 0) -> None:
    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    labels = resolve_labels(data["emotion"])
    print(f"label order: {labels}", flush=True)

    summary = [train_one(name, data, labels, limit) for name in models]

    print("\n===== summary =====", flush=True)
    print(
        f"{'model':<12}{'val Macro-F1':>14}{'test Acc':>10}{'test Macro-F1':>15}"
    )
    for row in summary:
        print(
            f"{row['model']:<12}{row['val_macro_f1']:>14.4f}"
            f"{row['test_accuracy']:>10.4f}{row['test_macro_f1']:>15.4f}"
        )


def train() -> None:
    """Train the three traditional models with the documented defaults."""
    run(["mfcc_svm", "full_svm", "full_rf"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train traditional acoustic emotion classifiers"
    )
    parser.add_argument(
        "--models",
        default="mfcc_svm,full_svm,full_rf",
        help="comma-separated subset of: mfcc_svm,full_svm,full_rf",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N training rows for a smoke run; 0 means all",
    )
    args = parser.parse_args()

    names = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}; choose from {list(CONFIGS)}")

    run(names, limit=args.limit)


if __name__ == "__main__":
    main()
