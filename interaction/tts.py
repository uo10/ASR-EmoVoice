"""Turn a completed dialogue reply into a local WAV file using MiniMax or local Kokoro."""

import logging
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf

DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "kokoro-int8-multi-lang-v1_1"
)
_engine_lock = Lock()


@lru_cache(maxsize=1)
def _load_engine(model_dir: Path):
    """Load the same INT8 bundle as scripts/download_kokoro.py."""
    def resource(name: str) -> str:
        path = model_dir / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing {path}. Run python scripts/download_kokoro.py")
        return path.as_posix()

    model = resource("model.int8.onnx")
    import sherpa_onnx

    kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
        model=model,
        voices=resource("voices.bin"),
        tokens=resource("tokens.txt"),
        lexicon=",".join(map(resource, ("lexicon-us-en.txt", "lexicon-zh.txt"))),
    )
    config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(kokoro=kokoro, provider="cpu", num_threads=4),
        rule_fsts=",".join(map(resource, ("phone-zh.fst", "date-zh.fst", "number-zh.fst"))),
    )
    if not config.validate():
        raise ValueError(f"Invalid Kokoro configuration in {model_dir}")
    return sherpa_onnx.OfflineTts(config)


def _chunks(text: str):
    """Bound long unpunctuated replies and prefer breaks between clauses."""
    while len(text) > 100:
        end = max(text.rfind(mark, 0, 100) for mark in "。！？；，、,.!?; ") + 1
        if end < 40:
            end = 100
        yield text[:end].strip()
        text = text[end:].lstrip()
    if text:
        yield text


def synthesize(
    text: str, rate: str = "+0%", pitch: str = "+0Hz", *, emotion: str | None = None
) -> str:
    """Return a unique PCM WAV path. The caller owns the file after playback.

    Errors propagate to process_audio, which retains the original text reply.
    """
    text = " ".join(text.split())
    if not text:
        raise ValueError("Cannot synthesize an empty reply")
    if pitch not in ("+0Hz", "0Hz", "-0Hz"):
        raise ValueError("Independent pitch adjustment is not supported")
    if not re.fullmatch(r"[+-]?\d+%", rate) or not -50 <= int(rate[:-1]) <= 100:
        raise ValueError("Use a percentage rate between -50% and +100%")
    speed = 1 + int(rate[:-1]) / 100
    provider = os.getenv("EMOVOICE_TTS_PROVIDER", "kokoro").strip().lower()
    if provider == "minimax":
        from interaction.minimax import MiniMaxError, synthesize_wav

        fallback = os.getenv("EMOVOICE_TTS_FALLBACK", "kokoro").strip().lower()
        if fallback not in ("none", "kokoro"):
            raise ValueError("EMOVOICE_TTS_FALLBACK must be kokoro or none")
        try:
            return synthesize_wav(text, emotion, speed)
        except MiniMaxError as exc:
            if fallback == "none":
                raise
            logging.getLogger(__name__).warning("%s. Using local Kokoro", exc)
    elif provider != "kokoro":
        raise ValueError("EMOVOICE_TTS_PROVIDER must be kokoro or minimax")
    return _kokoro(text, speed)


def _kokoro(text: str, speed: float) -> str:
    speaker = int(os.getenv("EMOVOICE_TTS_SPEAKER_ID") or "3")
    model_dir = Path(os.getenv("EMOVOICE_TTS_MODEL_DIR") or DEFAULT_MODEL_DIR)

    # Serialize initialization and generation on the shared native engine.
    with _engine_lock:
        engine = _load_engine(model_dir.expanduser().resolve())
        if not 0 <= speaker < engine.num_speakers:
            raise ValueError(f"Speaker ID must be between 0 and {engine.num_speakers - 1}")
        with tempfile.NamedTemporaryFile(prefix="emovoice-", suffix=".wav", delete=False) as f:
            path = Path(f.name)
        try:
            with sf.SoundFile(path, "w", engine.sample_rate, 1, subtype="PCM_16") as wav:
                for chunk in _chunks(text):
                    audio = engine.generate(chunk, sid=speaker, speed=speed)
                    samples = np.asarray(audio.samples, dtype=np.float32)
                    if not samples.size or not np.isfinite(samples).all() or not samples.any():
                        raise RuntimeError("Kokoro returned invalid or silent audio")
                    wav.write(samples)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return str(path)
