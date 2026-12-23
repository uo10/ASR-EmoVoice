"""Traditional acoustic backend backed by joblib model bundles. Owner: B.

``predict_acoustic`` is the single inference entry shared by ``core.pipeline``
and ``experiments.evaluate_ser``. It loads ``models/acoustic_<name>.joblib``
once, extracts the 89-dim handcrafted vector, slices it with the bundle's
``feature_slice`` and reorders probabilities by label name into the frozen
``DATASET_LABELS`` order. A bundle that does not cover all seven labels is
rejected instead of being padded with zeros.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from core.schemas import (
    DATASET_LABELS,
    AudioSample,
    EmotionResult,
    argmax_label,
    validate_distribution,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL = "mfcc_svm"

BUNDLE_KEYS = ("pipeline", "labels", "classes", "feature_slice")

_BUNDLE_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()


def bundle_path(model: str = DEFAULT_MODEL) -> Path:
    """Return the joblib path for ``model``."""
    return MODELS_DIR / f"acoustic_{model}.joblib"


def _validate_bundle(bundle: object, path: Path) -> None:
    """Reject bundles that cannot produce a contract-compliant 7-class result."""
    if not isinstance(bundle, dict):
        raise ValueError(f"model bundle is not a dict: {path}")

    missing_keys = [key for key in BUNDLE_KEYS if key not in bundle]
    if missing_keys:
        raise ValueError(f"model bundle {path.name} misses keys: {missing_keys}")

    labels = list(bundle["labels"])
    if labels != list(DATASET_LABELS):
        raise ValueError(
            f"model bundle {path.name} labels {labels} do not match "
            f"DATASET_LABELS {list(DATASET_LABELS)}"
        )

    classes = list(bundle["classes"])
    missing_classes = [label for label in DATASET_LABELS if label not in classes]
    if missing_classes:
        raise ValueError(
            f"model bundle {path.name} does not cover all seven labels; "
            f"missing {missing_classes}"
        )
    extra_classes = [label for label in classes if label not in DATASET_LABELS]
    if extra_classes:
        raise ValueError(
            f"model bundle {path.name} has labels outside the contract: {extra_classes}"
        )

    start, stop = bundle["feature_slice"]
    if not (0 <= int(start) < int(stop)):
        raise ValueError(
            f"model bundle {path.name} has an invalid feature_slice: {bundle['feature_slice']}"
        )

    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError(
            f"model bundle {path.name} pipeline has no predict_proba; "
            "probabilities cannot be reported"
        )
    model_classes = list(getattr(pipeline, "classes_", []))
    if model_classes and model_classes != classes:
        raise ValueError(
            f"model bundle {path.name} classes {classes} disagree with "
            f"pipeline.classes_ {model_classes}"
        )


def load_bundle(model: str = DEFAULT_MODEL) -> dict:
    """Load and cache one trained bundle.

    Raises ``FileNotFoundError`` when the joblib file is missing and
    ``ValueError`` when it does not follow the training schema.
    """
    path = bundle_path(model)
    key = str(path)
    with _CACHE_LOCK:
        if key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]
        if not path.is_file():
            raise FileNotFoundError(f"traditional model bundle not found: {path}")

        import joblib

        bundle = joblib.load(path)
        _validate_bundle(bundle, path)
        _BUNDLE_CACHE[key] = bundle
        return bundle


def probabilities_from_features(features: np.ndarray, bundle: dict) -> np.ndarray:
    """Slice ``features`` and return probabilities in ``DATASET_LABELS`` order."""
    vector = np.asarray(features, dtype=np.float64).reshape(-1)
    start, stop = int(bundle["feature_slice"][0]), int(bundle["feature_slice"][1])
    if vector.size < stop:
        raise ValueError(f"expected at least {stop} features, got {vector.size}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("features contain NaN/Inf")

    raw = np.asarray(
        bundle["pipeline"].predict_proba(vector[start:stop].reshape(1, -1)),
        dtype=np.float64,
    )
    classes = list(bundle["classes"])
    if raw.shape != (1, len(classes)):
        raise ValueError(
            f"predict_proba returned shape {raw.shape}, expected (1, {len(classes)})"
        )

    index = {label: position for position, label in enumerate(DATASET_LABELS)}
    aligned = np.zeros(len(DATASET_LABELS), dtype=np.float64)
    for column, class_name in enumerate(classes):
        aligned[index[class_name]] = raw[0, column]
    return validate_distribution(aligned)


def predict_acoustic(
    audio: AudioSample, model: str = DEFAULT_MODEL
) -> EmotionResult:
    """Predict seven-class probabilities for one preprocessed utterance.

    Feature extraction is excluded from ``latency_ms`` so the value stays
    comparable with earlier evaluation runs, which timed ``predict_proba`` only.
    """
    from audio.feature_extraction import extract_features

    bundle = load_bundle(model)
    features = extract_features(audio)

    started = time.perf_counter()
    probabilities = probabilities_from_features(features, bundle)
    latency_ms = (time.perf_counter() - started) * 1000.0

    return EmotionResult(
        probabilities=probabilities,
        label=argmax_label(probabilities),
        confidence=float(np.max(probabilities)),
        latency_ms=latency_ms,
        available=True,
        quality=1.0,
    )
