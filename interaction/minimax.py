"""Synchronous MiniMax mainland T2A. Never log API keys, replies or raw errors."""

import io
import os
import tempfile
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

URL = "https://api.minimax.cn/v1/t2a_v2"
# User label -> assistant affect and relative pace.
STYLES = {
    "happy": ("happy", 1.05),
    "sad": ("calm", 0.90),
    "angry": ("calm", 0.94),
    "fearful": ("calm", 0.92),
    "disgusted": ("calm", 0.97),
    "surprised": ("surprised", 1.02),
    "neutral": ("calm", 1.0),
}


class MiniMaxError(RuntimeError):
    """A sanitized error suitable for fallback diagnostics."""


def _request(payload):
    key = os.getenv("EMOVOICE_TTS_API_KEY", "").strip()
    if not key:
        raise MiniMaxError("Missing EMOVOICE_TTS_API_KEY")
    try:
        response = httpx.post(
            URL, json=payload, headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(20, connect=5),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise MiniMaxError(f"MiniMax HTTP {exc.response.status_code}") from None
    except (httpx.HTTPError, UnicodeError):
        raise MiniMaxError("MiniMax connection failed") from None

    try:
        result = response.json()
        code = result["base_resp"]["status_code"]
        if type(code) is not int or code != 0:
            status = code if type(code) is int else "unknown"
            raise MiniMaxError(f"MiniMax API error {status}")
        raw = bytes.fromhex(result["data"]["audio"])
        with sf.SoundFile(io.BytesIO(raw)) as wav:
            if wav.format != "WAV" or wav.channels != 1 or wav.samplerate != 24000:
                raise MiniMaxError("Unexpected MiniMax WAV format")
            samples = wav.read(dtype="float32")
    except (ValueError, KeyError, TypeError, sf.LibsndfileError):
        raise MiniMaxError("Invalid MiniMax audio response") from None
    if not np.isfinite(samples).all() or not samples.any():
        raise MiniMaxError("Invalid or silent MiniMax audio")
    return samples


def synthesize_wav(text: str, emotion: str | None, speed: float) -> str:
    affect, pace = STYLES.get(emotion, STYLES["neutral"])
    samples = _request({
        "model": os.getenv("EMOVOICE_TTS_MODEL") or "speech-2.6-hd",
        "text": text,
        "stream": False,
        "output_format": "hex",
        "voice_setting": {
            "voice_id": os.getenv("EMOVOICE_TTS_VOICE_ID") or "male-qn-qingse",
            "emotion": affect,
            "speed": round(max(0.5, min(2.0, speed * pace)), 3),
        },
        "audio_setting": {"format": "wav", "sample_rate": 24000, "channel": 1},
    })
    with tempfile.NamedTemporaryFile(prefix="emovoice-", suffix=".wav", delete=False) as f:
        path = Path(f.name)
    try:
        sf.write(path, samples, 24000, subtype="PCM_16")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path)
