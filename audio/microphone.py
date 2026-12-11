"""Capture a microphone as a stream of 16 kHz mono float32 audio."""

from collections.abc import Callable
from queue import Empty, Full, Queue
from threading import Event

import numpy as np

from audio.preprocessing import TARGET_SAMPLE_RATE


def capture_microphone(
    on_audio: Callable[[np.ndarray], None],
    *,
    stop: Event,
    device: int | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Stream blocks to the caller and drain pending samples on normal stop."""
    import sounddevice as sd
    import soxr

    info = sd.query_devices(device, "input")
    rate = info["default_samplerate"]
    channels = 1
    try:
        sd.check_input_settings(device=device, channels=1, samplerate=rate, dtype="float32")
    except sd.PortAudioError:
        if info["max_input_channels"] < 2:
            raise
        channels = 2

    resampler = None
    if rate != TARGET_SAMPLE_RATE:
        resampler = soxr.ResampleStream(
            rate, TARGET_SAMPLE_RATE, 1, dtype="float32", quality="MQ"
        )

    # Keep the PortAudio callback independent of VAD and ASR inference.
    captured: Queue[np.ndarray] = Queue(maxsize=200)
    overflow = Event()

    def capture(audio, _frames, _time, status) -> None:
        try:
            if status.input_overflow:
                raise Full
            captured.put_nowait(audio.copy())
        except Full:
            overflow.set()
            raise sd.CallbackAbort from None

    def dispatch(audio: np.ndarray) -> None:
        mono = audio[:, 0] if channels == 1 else audio.mean(axis=1)
        if resampler is not None:
            mono = resampler.resample_chunk(mono)
        if mono.size:
            on_audio(mono)

    with sd.InputStream(
        device=device,
        channels=channels,
        samplerate=rate,
        dtype="float32",
        blocksize=round(rate / 10),
        callback=capture,
    ) as stream:
        if on_ready is not None:
            on_ready(info["name"])
        while not stop.is_set() and not overflow.is_set():
            try:
                audio = captured.get(timeout=0.1)
            except Empty:
                if not stream.active and not overflow.is_set():
                    raise RuntimeError("麦克风已断开或音频流已停止。")
            else:
                dispatch(audio)

    if overflow.is_set():
        raise RuntimeError("麦克风缓冲区溢出，录音或推理速度跟不上实时输入。")

    while not captured.empty():
        dispatch(captured.get_nowait())
    if resampler is not None:
        tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
        if tail.size:
            on_audio(tail)
