"""Shared interface for transcribing one completed audio segment."""

import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Protocol

from core.schemas import ASRResult, AudioSample


class ASRBackend(Protocol):
    def recognize(self, audio: AudioSample) -> str:
        """Return the transcript of one complete segment."""
        ...


@lru_cache(maxsize=1)
def _default_backend(model_dir: Path | None) -> ASRBackend:
    from semantic.qwen_asr import DEFAULT_MODEL_DIR, QwenASR

    return QwenASR(model_dir if model_dir is not None else DEFAULT_MODEL_DIR)


def transcribe(audio: AudioSample, *, backend: ASRBackend | None = None) -> ASRResult:
    """Transcribe a segment and report inference latency in milliseconds."""
    if audio.waveform.size == 0:
        return ASRResult(text="", available=False)

    if backend is None:
        model_dir = os.getenv("EMOVOICE_ASR_MODEL_DIR")
        backend = _default_backend(Path(model_dir).expanduser().resolve() if model_dir else None)

    started = perf_counter()
    text = backend.recognize(audio).strip()
    return ASRResult(
        text=text,
        latency_ms=(perf_counter() - started) * 1000,
        available=bool(text),
    )
