"""Shared contracts. Coordinate any change with all team members."""
from dataclasses import dataclass
import numpy as np

EMOTIONS = ("happy", "sad", "angry", "neutral")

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
