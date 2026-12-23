"""Shared interface for transcribing one completed audio segment."""

import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Protocol

from core.schemas import ASRResult, AudioSample, DATASET_LABELS


_load_lock = Lock()
# Remove backend control tokens and known annotations, preserving literal
# bracketed content such as [第一章] in dictated text.
_TAG = re.compile(
    r"<\|[^|<>\r\n]+\|>|<asr_text>|\[/?(?:"
    + "|".join(map(re.escape, DATASET_LABELS))
    + r"|over|interrupted|laughing|sobbing|crying|screaming|laughter|noise|music"
    r"|silence|applause|surprise|disgust|fear|anger|sadness|happiness)/?\]",
    re.IGNORECASE,
)


def clean_transcript(text: str) -> str:
    """Strip ASR annotations before display, classification and CER scoring."""
    return " ".join(_TAG.sub("", text).split())


class ASRBackend(Protocol):
    def recognize(self, audio: AudioSample) -> str:
        """Return the transcript of one complete segment."""
        ...


@lru_cache(maxsize=1)
def _default_backend(model_dir: Path | None) -> ASRBackend:
    from semantic.qwen_asr import DEFAULT_MODEL_DIR, QwenASR

    return QwenASR(model_dir if model_dir is not None else DEFAULT_MODEL_DIR)


def transcribe(audio: AudioSample, *, backend: ASRBackend | None = None) -> ASRResult:
    """Time a complete attempt, including lazy initialization and failures."""
    if audio.waveform.size == 0:
        return ASRResult(text="", available=False)

    started = perf_counter()
    try:
        if backend is None:
            model_dir = os.getenv("EMOVOICE_ASR_MODEL_DIR")
            path = Path(model_dir).expanduser().resolve() if model_dir else None
            # lru_cache alone allows concurrent misses to load duplicate models.
            with _load_lock:
                backend = _default_backend(path)
        raw = backend.recognize(audio)
    except Exception:
        # A failed segment must not abort the remaining recording.
        raw = ""
    text = clean_transcript(raw) if isinstance(raw, str) else ""
    return ASRResult(
        text=text,
        latency_ms=(perf_counter() - started) * 1000,
        available=bool(text),
    )
