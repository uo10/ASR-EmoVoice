"""Frozen HuBERT Base + SVM acoustic backend. Owner: B.

Pipeline: 16 kHz mono waveform -> frozen HuBERT Base -> mean-pooled last hidden
state (768-d) -> ``StandardScaler + SVC`` bundle -> softmax over the seven
shared labels. The SVC is trained with ``probability=False``, so scores come
from ``decision_function`` and are turned into a distribution with a softmax,
exactly as in ``scripts/redivide_hubert.py``.

This backend always covers the seven labels (``quality=1.0``); it has no native
"other/unknown" mass and therefore never rejects on its own.
"""

from __future__ import annotations

import os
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
DEFAULT_ENCODER_DIR = MODELS_DIR / "hubert_base_ls960"
BUNDLE_KEYS = ("pipeline", "labels", "classes")

_ENCODER_CACHE: dict[str, tuple[object, str]] = {}
_BUNDLE_CACHE: dict[str, dict] = {}
_CACHE_LOCK = threading.Lock()


def bundle_path() -> Path:
    """Return the exported classifier path."""
    return MODELS_DIR / "acoustic_hubert_svm.joblib"


def _validate_bundle(bundle: object, path: Path) -> None:
    if not isinstance(bundle, dict):
        raise ValueError(f"model bundle is not a dict: {path}")

    missing = [key for key in BUNDLE_KEYS if key not in bundle]
    if missing:
        raise ValueError(f"model bundle {path.name} misses keys: {missing}")
    if list(bundle["labels"]) != list(DATASET_LABELS):
        raise ValueError(
            f"model bundle {path.name} labels {list(bundle['labels'])} do not match "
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

    if not hasattr(bundle["pipeline"], "decision_function"):
        raise ValueError(
            f"model bundle {path.name} pipeline has no decision_function; "
            "scores cannot be reported"
        )
    if bundle.get("feature_kind") not in (None, "hubert_mean_pooled"):
        raise ValueError(
            f"model bundle {path.name} is not a HuBERT bundle: "
            f"feature_kind={bundle.get('feature_kind')!r}"
        )


def load_bundle(path: str | Path | None = None) -> dict:
    """Load and cache the exported classifier bundle."""
    target = Path(path) if path is not None else bundle_path()
    key = str(target)
    with _CACHE_LOCK:
        if key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]
        if not target.is_file():
            raise FileNotFoundError(
                f"HuBERT classifier bundle not found: {target}; "
                "run scripts/export_hubert_svm.py first"
            )

        import joblib

        bundle = joblib.load(target)
        _validate_bundle(bundle, target)
        _BUNDLE_CACHE[key] = bundle
        return bundle


def load_encoder(model_dir: str | Path | None = None) -> tuple[object, str]:
    """Load and cache the frozen HuBERT encoder plus its device."""
    target = Path(model_dir) if model_dir is not None else DEFAULT_ENCODER_DIR
    key = str(target)
    with _CACHE_LOCK:
        if key in _ENCODER_CACHE:
            return _ENCODER_CACHE[key]
        if not (target / "config.json").is_file():
            raise FileNotFoundError(
                f"HuBERT encoder not found: {target}; expected config.json"
            )

        import torch
        from transformers import HubertModel

        requested = os.getenv("EMOVOICE_HUBERT_DEVICE", "").strip().lower()
        if requested in ("cpu", "cuda"):
            device = requested
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = HubertModel.from_pretrained(str(target), local_files_only=True)
        model.to(device).eval()
        _ENCODER_CACHE[key] = (model, device)
        return model, device


def embedding_from_waveform(audio: AudioSample) -> np.ndarray:
    """Return the mean-pooled last hidden state for one utterance."""
    import torch

    waveform = np.ascontiguousarray(audio.waveform, dtype=np.float32).reshape(-1)
    if waveform.size == 0:
        raise ValueError("cannot extract a HuBERT embedding from an empty waveform")

    model, device = load_encoder()
    with torch.inference_mode():
        source = torch.from_numpy(waveform).to(device).view(1, -1)
        hidden = model(input_values=source).last_hidden_state
        return hidden.mean(dim=1)[0].float().cpu().numpy()


def probabilities_from_embedding(embedding: np.ndarray, bundle: dict) -> np.ndarray:
    """Map one HuBERT embedding to a label-aligned probability vector."""
    vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    if not np.all(np.isfinite(vector)):
        raise ValueError("HuBERT embedding contains NaN/Inf")

    scores = np.asarray(bundle["pipeline"].decision_function(vector), dtype=np.float64)
    classes = list(bundle["classes"])
    if scores.shape != (1, len(classes)):
        raise ValueError(
            f"decision_function returned shape {scores.shape}, expected (1, {len(classes)})"
        )

    index = {label: position for position, label in enumerate(classes)}
    ordered = np.array([scores[0, index[label]] for label in DATASET_LABELS])
    shifted = ordered - ordered.max()
    exp = np.exp(shifted)
    return validate_distribution(exp / exp.sum())


def predict_acoustic(audio: AudioSample) -> EmotionResult:
    """Predict seven-class probabilities; latency covers encoder and SVM."""
    bundle = load_bundle()

    started = time.perf_counter()
    embedding = embedding_from_waveform(audio)
    probabilities = probabilities_from_embedding(embedding, bundle)
    latency_ms = (time.perf_counter() - started) * 1000.0

    return EmotionResult(
        probabilities=probabilities,
        label=argmax_label(probabilities),
        confidence=float(np.max(probabilities)),
        latency_ms=latency_ms,
        available=True,
        quality=1.0,
    )
