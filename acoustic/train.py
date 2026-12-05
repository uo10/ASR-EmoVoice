"""传统声学模型训练与评估。Owner: B。

用法:
    python acoustic/train.py                         # 训练全部三组
    python acoustic/train.py --models mfcc_svm,full_svm
    python acoustic/train.py --limit 2000            # 仅用于联调的小样本试跑

输入:  data/processed/features.npz
输出:  models/acoustic_<name>.joblib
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

from core.schemas import EMOTIONS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "experiments/results"

# 数据集 emotion_result 的原始顺序，用于 A 尚未更新 EMOTIONS 时兜底
DATASET_LABELS = ("happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful")
MFCC_DIM = 78

CONFIGS = {
    "mfcc_svm": {
        "feature_slice": (0, MFCC_DIM),
        "kind": "svm",
        "desc": "78 维 MFCC/Δ/ΔΔ + SVM",
    },
    "full_svm": {
        "feature_slice": (0, 89),
        "kind": "svm",
        "desc": "89 维完整特征 + SVM",
    },
    "full_rf": {
        "feature_slice": (0, 89),
        "kind": "rf",
        "desc": "89 维完整特征 + 随机森林",
    },
}

SVM_GRID = [{"clf__C": c} for c in (0.1, 1.0, 10.0)]
RF_GRID = [{"clf__n_estimators": n} for n in (200, 400)]


def resolve_labels(y: np.ndarray) -> list[str]:
    """优先用 schemas 的标签顺序；A 尚未更新时退回数据集原始顺序。"""
    present = set(np.unique(y).tolist())
    if set(EMOTIONS) == present:
        return list(EMOTIONS)

    fallback = [label for label in DATASET_LABELS if label in present]
    fallback += sorted(present - set(fallback))
    print(
        f"[警告] schemas.EMOTIONS 仍是 {len(EMOTIONS)} 类，"
        f"本次按数据集 {len(fallback)} 类训练: {fallback}",
        flush=True,
    )
    return fallback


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
            f"    参数 {params} | val Macro-F1 {score:.4f} | {time.time() - start:.1f}s",
            flush=True,
        )
        if score > best_score:
            best_score, best_pipeline, best_params = score, pipeline, params

    assert best_pipeline is not None
    return best_score, best_pipeline, best_params


def evaluate(
    pipeline: Pipeline, X: np.ndarray, y: np.ndarray, labels: list[str]
) -> tuple[np.ndarray, np.ndarray, dict]:
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)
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
    return predictions, probabilities, metrics


def save_confusion(
    y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], path: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("    matplotlib 不可用，跳过混淆矩阵图片", flush=True)
        return

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display = ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(xticks_rotation=45, cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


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
        print(f"    [联调模式] train 仅使用前 {limit} 条", flush=True)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    ids_test = data["sample_id"][test_mask]

    print(
        f"\n[{name}] {config['desc']} | 特征 {start}-{stop} ({stop - start} 维) | "
        f"train {len(y_train)} / val {len(y_val)} / test {len(y_test)}",
        flush=True,
    )

    val_score, pipeline, best_params = search_on_validation(
        X_train, y_train, X_val, y_val, config["kind"]
    )

    test_predictions, test_probabilities, metrics = evaluate(
        pipeline, X_test, y_test, labels
    )
    print(
        f"    test: Acc {metrics['accuracy']:.4f} | Macro-F1 {metrics['macro_f1']:.4f}",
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

    with (RESULTS_DIR / f"acoustic_{name}_test_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "true", "pred", "confidence"])
        for sample_id, truth, pred, proba in zip(
            ids_test, y_test, test_predictions, test_probabilities
        ):
            writer.writerow([sample_id, truth, pred, f"{float(np.max(proba)):.4f}"])

    return {
        "model": name,
        "val_macro_f1": val_score,
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
    }


def run(models: list[str], limit: int = 0) -> None:
    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    labels = resolve_labels(data["emotion"])
    print(f"标签顺序: {labels}", flush=True)

    summary = [train_one(name, data, labels, limit) for name in models]

    print("\n===== 汇总 =====", flush=True)
    print(f"{'模型':<12}{'val Macro-F1':>14}{'test Acc':>10}{'test Macro-F1':>15}")
    for row in summary:
        print(
            f"{row['model']:<12}{row['val_macro_f1']:>14.4f}"
            f"{row['test_accuracy']:>10.4f}{row['test_macro_f1']:>15.4f}"
        )


def train() -> None:
    """按文档默认配置训练三组传统模型。"""
    run(["mfcc_svm", "full_svm", "full_rf"])


def main() -> None:
    parser = argparse.ArgumentParser(description="训练传统声学情绪分类模型")
    parser.add_argument(
        "--models",
        default="mfcc_svm,full_svm,full_rf",
        help="逗号分隔: mfcc_svm,full_svm,full_rf",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="仅取训练集前 N 条做联调，0 表示全部",
    )
    args = parser.parse_args()

    names = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        raise SystemExit(f"未知模型: {unknown}，可选: {list(CONFIGS)}")

    run(names, limit=args.limit)


if __name__ == "__main__":
    main()
