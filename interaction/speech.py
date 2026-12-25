"""Audio capture, transcription, dialogue and playback."""

import os
from concurrent.futures import CancelledError
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from queue import Queue
from threading import Lock, Thread

import numpy as np

from audio.microphone import capture_microphone
from audio.preprocessing import preprocess
from audio.vad import DEFAULT_VAD_DIR, FsmnSpeechSegmenter, VAD_CHUNK_SAMPLES
from core import pipeline
from core.schemas import AudioSample, DATASET_LABELS, UNCERTAIN_LABEL
from semantic.asr import transcribe
from semantic.qwen_asr import DEFAULT_MODEL_DIR, QwenASR


def model_path(variable, default):
    override = os.getenv(variable)
    if override:
        return Path(override).expanduser()
    shared = default.parents[2] / "models" / default.name
    return shared if not default.exists() and shared.is_dir() else default


_model_lock = Lock()


def recognizer():
    with _model_lock:
        return _load_models()


@lru_cache(maxsize=1)
def _load_models():
    vad = FsmnSpeechSegmenter.from_directory(model_path("EMOVOICE_VAD_DIR", DEFAULT_VAD_DIR))
    return vad, QwenASR(model_path("EMOVOICE_ASR_MODEL_DIR", DEFAULT_MODEL_DIR))


def spectrum(block, rate=16000):
    """Log-spaced FFT magnitudes with a soft noise floor."""
    if len(block) < 128:
        return [0.0] * 24
    size = max(2048, len(block))
    bins = np.abs(np.fft.rfft(block * np.hanning(len(block)), n=size)) / len(block)
    edges = np.rint(np.geomspace(80, 7600, 25) * size / rate).astype(int)
    peaks = [bins[a:max(a + 1, b)].max(initial=0) for a, b in zip(edges, edges[1:])]
    return np.clip((20 * np.log10(np.array(peaks) + 1e-7) + 76) / 52, 0, 1).tolist()


def decode(blocks, stop, emit, vad, backend, cancelled=None):
    """Replace provisional text on each preview, commit only at VAD boundaries."""
    segments = []
    committed = ""
    preview_interval = 16000
    elapsed = 0

    def commit(samples):
        nonlocal committed, elapsed
        elapsed = 0
        for sample in samples:
            if cancelled is not None and cancelled.is_set():
                break
            result = transcribe(sample, backend=backend)
            if result.available:
                segments.append(asdict(result))
                committed += result.text
        emit("partial", committed)

    while (block := blocks.get()) is not None:
        if cancelled is not None and cancelled.is_set():
            break
        elapsed += len(block)
        completed = vad.feed(block)
        if completed:
            commit(completed)
        # Skip stale previews if inference falls behind real time.
        if elapsed >= preview_interval and not stop.is_set() and blocks.empty():
            active = vad.preview()
            if active and active.waveform.size >= 9600:
                elapsed = 0
                preview = transcribe(active, backend=backend)
                emit("partial", committed + preview.text)
    commit(vad.finish())
    return segments


def record(stop, emit, *, retain=None, cancelled=None, source=None):
    blocks = Queue()
    errors = []
    raw = []

    def receive(block):
        if retain is not None:
            raw.append(block.copy())
        emit("spectrum", spectrum(block))
        blocks.put(block)

    def capture():
        try:
            (source or capture_microphone)(receive, stop=stop)
        except Exception as exc:
            errors.append(exc)
        finally:
            blocks.put(None)

    # Open the microphone immediately, even on the first model load.
    thread = Thread(target=capture)
    thread.start()
    try:
        vad, backend = recognizer()
        emit("ready", {"stage": "asr"})
        # Stop ends capture, but already queued audio still needs a final pass.
        if cancelled is None:
            segments = decode(blocks, stop, emit, vad, backend)
        else:
            segments = decode(blocks, stop, emit, vad, backend, cancelled)
    except Exception:
        _load_models.cache_clear()
        emit("unavailable", {"stage": "asr"})
        raise
    finally:
        stop.set()
        thread.join()
    if cancelled is not None and cancelled.is_set():
        return
    if errors:
        raise errors[0]
    if not segments or (retain is not None and not raw):
        emit("error", "没有听清，请再说一次")
    else:
        if retain is not None:
            retain(AudioSample(np.concatenate(raw)))
        emit("review", segments)


def transcribe_file(path, emit, *, retain=None, cancelled=None):
    """Preprocess and transcribe a local audio file, retaining it for emotion analysis."""
    if cancelled is not None and cancelled.is_set():
        return
    try:
        audio = preprocess(path)
    except FileNotFoundError:
        emit("error", "未找到音频文件，请重新选择")
        return
    except ValueError as exc:
        detail = str(exc)
        if "too short" in detail:
            emit("error", "音频过短，请选择至少 0.1 秒的音频")
        elif "near-silent" in detail:
            emit("error", "音频几乎无声，请检查文件内容")
        else:
            emit("error", "无法读取该音频文件，请使用 WAV / FLAC / OGG / MP3 格式")
        return

    if cancelled is not None and cancelled.is_set():
        return
    try:
        vad, backend = recognizer()
        emit("ready", {"stage": "asr"})
    except Exception:
        _load_models.cache_clear()
        emit("unavailable", {"stage": "asr"})
        raise

    if cancelled is not None and cancelled.is_set():
        return

    segments = []
    committed = ""

    def commit(samples):
        nonlocal committed
        for sample in samples:
            if cancelled is not None and cancelled.is_set():
                break
            result = transcribe(sample, backend=backend)
            if result.available and result.text.strip():
                segments.append(asdict(result))
                committed += result.text
                emit("partial", committed)

    waveform = audio.waveform
    fed = False
    try:
        for start in range(0, len(waveform), VAD_CHUNK_SAMPLES):
            if cancelled is not None and cancelled.is_set():
                return
            fed = True
            completed = vad.feed(waveform[start : start + VAD_CHUNK_SAMPLES])
            if completed:
                commit(completed)
        if not (cancelled is not None and cancelled.is_set()):
            commit(vad.finish())
            fed = False
    finally:
        if fed:
            vad.finish()

    if cancelled is not None and cancelled.is_set():
        return

    if not segments:
        fallback = transcribe(audio, backend=backend)
        if fallback.available and fallback.text.strip():
            segments.append(asdict(fallback))

    if cancelled is not None and cancelled.is_set():
        return

    if not segments:
        emit("error", "未在音频中识别到有效语音")
    else:
        if retain is not None:
            retain(audio)
        emit("review", segments)


def _wire_result(result):
    data = asdict(result)
    if result.probabilities is not None:
        data["probabilities"] = result.probabilities.tolist()
    return data


def respond(text, history, emit, *, audio=None, cancelled=None):
    def publish_analysis(acoustic, semantic, fusion):
        emit(
            "analysis",
            {
                "labels": list(DATASET_LABELS),
                "acoustic": _wire_result(acoustic),
                "semantic": _wire_result(semantic),
                "fusion": _wire_result(fusion),
            },
        )

    try:
        result = pipeline.process_turn(
            audio,
            history,
            reviewed_text=text,
            cancelled=cancelled,
            on_analysis=publish_analysis if audio is not None else None,
        )
    except CancelledError:
        return None
    fusion = result.fusion
    emit(
        "reply",
        {
            "content": result.reply,
            "emotion": UNCERTAIN_LABEL if fusion.is_uncertain else fusion.label,
            "confidence": None if fusion.is_uncertain else fusion.confidence,
            "semantic_ms": result.semantic.latency_ms,
        },
    )
    return result.reply, None if fusion.is_uncertain else fusion.label


def speak(text, stop, emit, *, emotion=None, notify_start=False):
    """Play synthesized speech and emit spectrum data from the output PCM blocks."""
    import sounddevice as sd
    import soundfile as sf
    from interaction.tts import synthesize

    path = Path(synthesize(text, emotion=emotion))
    try:
        if stop.is_set():
            return
        audio, rate = sf.read(path, dtype="float32")
        step = rate // 20
        with sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                             blocksize=step, latency="low") as stream:
            for offset in range(0, len(audio), step):
                if stop.is_set():
                    stream.abort()
                    break
                chunk = audio[offset:offset + step]
                if notify_start and offset == 0:
                    emit("playback_started")
                emit("spectrum", spectrum(chunk, rate))
                stream.write(chunk)
    finally:
        path.unlink(missing_ok=True)
