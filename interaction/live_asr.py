"""Connect microphone capture and speech segmentation to any ASR adapter."""

from collections.abc import Callable
from threading import Event

import numpy as np

from audio.microphone import capture_microphone
from audio.vad import FsmnSpeechSegmenter
from core.schemas import ASRResult, AudioSample
from semantic.asr import ASRBackend, transcribe


def transcribe_microphone(
    backend: ASRBackend,
    segmenter: FsmnSpeechSegmenter,
    on_segment: Callable[[AudioSample, ASRResult], None],
    *,
    stop: Event,
    input_device: int | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Deliver each completed segment together with its transcript."""

    def emit(segments: list[AudioSample]) -> None:
        for audio in segments:
            on_segment(audio, transcribe(audio, backend=backend))

    def feed(waveform: np.ndarray) -> None:
        emit(segmenter.feed(waveform))

    capture_microphone(feed, stop=stop, device=input_device, on_ready=on_ready)
    emit(segmenter.finish())
