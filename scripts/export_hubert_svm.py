"""Train and export the frozen HuBERT Base + SVM acoustic backend. Owner: B.

The recipe reproduces ``scripts/redivide_hubert.py`` exactly: 768-dim
mean-pooled HuBERT Base features with ``StandardScaler + SVC(rbf, C=1.0,
class_weight='balanced', probability=False)`` fitted on the official strict
train block (15,413 utterances). The exported bundle is consumed by
``acoustic.hubert_ser.predict_acoustic``.

Usage
    python scripts/export_hubert_svm.py
    python scripts/export_hubert_svm.py --features data/processed/hubert_base_features.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
HUBERT_PATH = PROJECT_ROOT / "data/processed/hubert_base_features.npz"
OUT_PATH = PROJECT_ROOT / "models/acoustic_hubert_svm.joblib"


def load_aligned_features(path: Path, expected_ids) -> np.ndarray:
    """Load frozen features and align them to ``expected_ids``."""
    if not path.is_file():
        raise SystemExit(
            f"HuBERT features not found: {path}\n"
            "Run scripts/hubert_extract_features.py first."
        )

    stored = dict(np.load(path, allow_pickle=False))
    stored_ids = [str(sid) for sid in stored["sample_id"]]
    index = {sid: position for position, sid in enumerate(stored_ids)}
    if len(index) != len(stored_ids):
        duplicates = [sid for sid, count in Counter(stored_ids).items() if count > 1]
        raise SystemExit(f"{path} has duplicate sample_ids, e.g. {sorted(duplicates)[:5]}")

    expected = [str(sid) for sid in expected_ids]
    missing = [sid for sid in expected if sid not in index]
    if missing:
        raise SystemExit(
            f"{path} is missing {len(missing)} of {len(expected)} sample_ids, "
            f"e.g. {missing[:5]}"
        )
    return stored["X"][np.array([index[sid] for sid in expected])].astype(np.float32)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            probability=False,
            random_state=42,
        )),
    ])


def ordered_probabilities(pipeline: Pipeline, features: np.ndarray) -> np.ndarray:
    """Softmax over decision scores, reordered to DATASET_LABELS."""
    classes = [str(label) for label in pipeline.named_steps["clf"].classes_]
    order = [classes.index(label) for label in DATASET_LABELS]
    scores = np.asarray(pipeline.decision_function(features))[:, order]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frozen HuBERT Base + SVM bundle")
    parser.add_argument("--features", default=str(HUBERT_PATH))
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()

    import joblib

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    ids = data["sample_id"].astype(str)
    emotions = data["emotion"].astype(str)
    split = data["split"].astype(str)
    features = load_aligned_features(Path(args.features), ids)

    train_mask = split == "train"
    test_mask = split == "test"
    if not train_mask.any() or not test_mask.any():
        raise SystemExit("features.npz must provide official train and test rows")

    pipeline = build_pipeline()
    started = time.time()
    pipeline.fit(features[train_mask], emotions[train_mask])
    fit_seconds = time.time() - started

    proba = ordered_probabilities(pipeline, features[test_mask])
    # Contract: label = argmax(probabilities), ties resolved by DATASET_LABELS order.
    y_pred = np.array([DATASET_LABELS[int(index)] for index in proba.argmax(axis=1)])
    accuracy = float(accuracy_score(emotions[test_mask], y_pred))
    macro_f1 = float(
        f1_score(emotions[test_mask], y_pred, average="macro", labels=list(DATASET_LABELS), zero_division=0)
    )

    classes = [str(label) for label in pipeline.named_steps["clf"].classes_]
    bundle = {
        "pipeline": pipeline,
        "labels": list(DATASET_LABELS),
        "classes": classes,
        "feature_kind": "hubert_mean_pooled",
        "feature_dim": int(features.shape[1]),
        "config": "hubert_svm",
        "train_size": int(train_mask.sum()),
        "test_size": int(test_mask.sum()),
        "fit_seconds": round(fit_seconds, 2),
        "reference_metrics": {"accuracy": accuracy, "macro_f1": macro_f1},
        "decision_rule": "argmax(softmax(decision_function))",
        "protocol": "strict_9to1 (official train / official test)",
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    print(
        f"exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) | "
        f"train {train_mask.sum()} | test Acc {accuracy:.4f} | Macro-F1 {macro_f1:.4f} | "
        f"fit {fit_seconds:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
