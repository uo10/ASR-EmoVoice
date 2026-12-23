"""Predict the emotion of a completed transcript using the shared contract."""

import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

import numpy as np

from core.schemas import (
    DATASET_LABELS,
    UNCERTAIN_LABEL,
    EmotionResult,
    argmax_label,
    validate_distribution,
)


# Match the experiment's transcript cleaning, including malformed overlap tags.
_TRANSCRIPT_TAG = re.compile(
    r"\[/?over/?(?:\]|(?=[^\x00-\x7f]|\[|$))|/over\]"
    r"|\[(?:interrupted|laughing|sobbing|crying|screaming)\]",
    re.IGNORECASE,
)
_model_load_lock = Lock()


class TextEmotionBackend(Protocol):
    def score(self, text: str) -> Mapping[str, float]:
        """Return one probability for each emotion, keyed by label."""
        ...


class BatchTextEmotionBackend(Protocol):
    def score_batch(self, texts: list[str]) -> list[Mapping[str, float]]: ...


@lru_cache(maxsize=1)
def _load_backend(model_dir: Path) -> TextEmotionBackend:
    from semantic.macbert import MacBERTEmotion

    return MacBERTEmotion(model_dir)


def _clean_text(text: str) -> str:
    return _TRANSCRIPT_TAG.sub("", text).replace("[", "").replace("]", "").strip()


def _result(scores: Mapping[str, float] | None, latency_ms: float) -> EmotionResult:
    if scores is None:
        return EmotionResult(
            probabilities=None,
            label=UNCERTAIN_LABEL,
            confidence=0.0,
            latency_ms=latency_ms,
            available=False,
            quality=0.0,
        )

    if scores.keys() != set(DATASET_LABELS):
        raise ValueError(f"Expected scores for all seven emotions, received {tuple(scores)}")
    probabilities = validate_distribution(
        np.array([scores[label] for label in DATASET_LABELS]), "text.probabilities"
    )
    return EmotionResult(
        probabilities=probabilities,
        label=argmax_label(probabilities),
        confidence=float(probabilities.max()),
        latency_ms=latency_ms,
    )


def predict_text_batch(
    texts: list[str], *, backend: BatchTextEmotionBackend
) -> list[EmotionResult]:
    """Preserve empty turns and share batch inference time among scored turns."""
    results = []
    inputs = []
    for text in texts:
        started = perf_counter()
        cleaned = _clean_text(text)
        if cleaned:
            inputs.append(cleaned)
            results.append(None)
        else:
            results.append(_result(None, (perf_counter() - started) * 1000))
    if not inputs:
        return results

    started = perf_counter()
    scores = backend.score_batch(inputs)
    latency_ms = (perf_counter() - started) * 1000 / len(inputs)
    if len(scores) != len(inputs):
        raise ValueError("Expected one score distribution per nonempty transcript")
    predictions = iter(scores)
    return [
        _result(next(predictions), latency_ms) if result is None else result
        for result in results
    ]


def predict_text(
    text: str, *, backend: TextEmotionBackend | None = None
) -> EmotionResult:
    """Classify a transcript and convert its scores to the fusion label order."""
    started = perf_counter()
    text = _clean_text(text)
    if not text:
        return _result(None, (perf_counter() - started) * 1000)

    if backend is None:
        from semantic.macbert import DEFAULT_MODEL_DIR

        configured_dir = os.getenv("EMOVOICE_TEXT_EMOTION_MODEL_DIR")
        model_dir = Path(configured_dir) if configured_dir else DEFAULT_MODEL_DIR
        with _model_load_lock:
            backend = _load_backend(model_dir.expanduser().resolve())

    started = perf_counter()
    scores = backend.score(text)
    return _result(scores, (perf_counter() - started) * 1000)
