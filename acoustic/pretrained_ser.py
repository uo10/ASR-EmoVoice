"""Pre-trained emotion2vec+ SER backend. Owner: B.

The model is loaded lazily and cached. Native emotion2vec+ outputs nine
labels (seven shared labels plus ``other`` and ``<unk>``). Predictions whose
top label falls outside the shared seven classes are reported as unavailable
instead of being forced into one of them.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from core.schemas import (
    DATASET_LABELS,
    UNCERTAIN_LABEL,
    AudioSample,
    EmotionResult,
    validate_distribution,
)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models/emotion2vec_plus_large"

_MODEL_CACHE: dict[str, object] = {}


def load_model(model_dir: str | Path | None = None):
    """Load and cache the emotion2vec+ model."""
    path = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        from funasr import AutoModel

        _MODEL_CACHE[key] = AutoModel(model=key, disable_update=True)
    return _MODEL_CACHE[key]


def split_native_scores(
    labels: list[str], scores: list[float]
) -> tuple[np.ndarray, float, str]:
    """Map native emotion2vec+ outputs to the shared label order.

    Returns the seven-class mass vector, the total mass outside the shared
    labels, and the native top-1 label name (lowercase, without the Chinese
    prefix).
    """
    known = np.zeros(len(DATASET_LABELS), dtype=np.float64)
    index = {label: position for position, label in enumerate(DATASET_LABELS)}
    outside_mass = 0.0

    for raw_label, score in zip(labels, scores):
        name = raw_label.rsplit("/", 1)[-1].strip().lower()
        value = float(score)
        if name in index:
            known[index[name]] += value
        else:
            outside_mass += value

    top_name = labels[int(np.argmax(scores))].rsplit("/", 1)[-1].strip().lower()
    return known, outside_mass, top_name


def predict_acoustic(audio: AudioSample) -> EmotionResult:
    """Predict emotion probabilities from a 16 kHz mono waveform.

    ``confidence`` is the native probability of the most likely shared label
    before renormalisation, which equals ``known_mass * max(probabilities)``.

    It is neither of the two values that are easy to mistake for it:

    - Not ``max(probabilities)``. The renormalisation divides out the mass that
      fell outside the seven labels, so native ``happy`` 0.55 with 0.35 outside
      would report 0.85 for a prediction the model only half believes.
    - Not ``known_mass`` alone. A clip whose native mass is almost entirely
      inside the seven labels but spread evenly across them would report 0.99
      while every class is equally likely.

    For a backend that emits exactly the seven labels, ``known_mass`` is 1 and
    the value reduces to ``max(probabilities)``, so the shared contract holds
    unchanged for those models. ``quality`` keeps the coverage meaning
    (``known_mass``) so the two failure modes stay separable downstream.
    """
    model = load_model()
    start = time.perf_counter()
    waveform = np.ascontiguousarray(audio.waveform, dtype=np.float32).reshape(-1)

    output = model.generate(
        input=waveform,
        fs=int(audio.sample_rate),
        granularity="utterance",
        extract_embedding=False,
    )
    if isinstance(output, tuple):
        output = output[0]
    item = output[0]
    labels = item["labels"]
    scores = item["scores"]

    known, outside_mass, top_name = split_native_scores(labels, scores)
    known_mass = float(known.sum())
    latency_ms = (time.perf_counter() - start) * 1000.0

    if top_name not in DATASET_LABELS or known_mass <= 0.0:
        return EmotionResult(
            probabilities=None,
            label=UNCERTAIN_LABEL,
            confidence=0.0,
            latency_ms=latency_ms,
            available=False,
            quality=known_mass,
        )

    probabilities = validate_distribution(known / known_mass)
    return EmotionResult(
        probabilities=probabilities,
        label=top_name,
        # ``known.max()`` rather than ``known_mass * max(probabilities)``: the
        # two are equal, but this form avoids a division and a multiplication
        # round trip that could disagree in the last ulp.
        confidence=float(known.max()),
        latency_ms=latency_ms,
        available=True,
        quality=known_mass,
    )
