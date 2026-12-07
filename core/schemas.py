"""Shared contracts. Coordinate any change with all team members."""
from dataclasses import dataclass

import numpy as np

# Frozen label order. Every probability column, label mapping, confusion matrix
# and reply strategy follows this order. Do not reorder or extend it.
DATASET_LABELS = ("happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful")
NUM_CLASSES = len(DATASET_LABELS)  # 7

# Compatibility alias only. Never maintain a second label table.
EMOTIONS = DATASET_LABELS

# Rejection / unavailable state. Not an eighth training class.
UNCERTAIN_LABEL = "uncertain"

# Absolute tolerance for sum-to-one checks on probability vectors.
SUM_TOLERANCE = 1e-6


@dataclass
class AudioSample:
    waveform: np.ndarray
    sample_rate: int = 16000


@dataclass
class ASRResult:
    text: str
    latency_ms: float = 0.0
    available: bool = True


@dataclass
class EmotionResult:
    probabilities: np.ndarray | None
    label: str
    confidence: float
    latency_ms: float
    available: bool = True
    quality: float = 1.0


@dataclass
class FusionResult:
    probabilities: np.ndarray | None
    label: str
    confidence: float
    acoustic_weight: float
    text_weight: float
    conflict_score: float
    is_uncertain: bool


@dataclass
class InteractionResult:
    asr: ASRResult
    acoustic: EmotionResult
    semantic: EmotionResult
    fusion: FusionResult
    reply: str
    audio_path: str | None = None


def validate_distribution(probabilities: np.ndarray | None, name: str = "probabilities") -> np.ndarray:
    """Validate a probability vector over ``DATASET_LABELS``.

    Accepts a finite, nonnegative array of shape ``(NUM_CLASSES,)`` whose values
    sum to one within ``SUM_TOLERANCE``. Returns the vector as ``float64``
    without mutating the input. Raises ``ValueError`` otherwise, including for
    vectors built for the previous four-class contract.
    """
    if probabilities is None:
        raise ValueError(f"{name} is None; use available=False instead of a placeholder vector")

    vector = np.asarray(probabilities, dtype=np.float64)
    if vector.shape != (NUM_CLASSES,):
        raise ValueError(f"{name} must have shape ({NUM_CLASSES},), got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(vector < 0):
        raise ValueError(f"{name} contains negative values")
    total = float(vector.sum())
    if abs(total - 1.0) > SUM_TOLERANCE:
        raise ValueError(f"{name} must sum to 1 within {SUM_TOLERANCE}, got {total}")
    return vector


def argmax_label(probabilities: np.ndarray) -> str:
    """Return the label with the highest probability.

    Ties resolve to the earliest label in ``DATASET_LABELS``, which is the fixed
    order required by the shared contract.
    """
    vector = validate_distribution(probabilities)
    return DATASET_LABELS[int(np.argmax(vector))]
