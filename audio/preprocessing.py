"""Audio preprocessing. Owner: B.

Produces mono float32 waveforms at 16 kHz for feature extraction and models.
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from core.schemas import AudioSample

TARGET_SAMPLE_RATE = 16000
MIN_DURATION_SEC = 0.1
# Near-silence RMS threshold (about -80 dBFS).
SILENCE_RMS = 1e-4


def preprocess(path: str) -> AudioSample:
    """Load an audio file and return a 16 kHz mono waveform.

    - Multi-channel input is averaged into mono.
    - Non-16 kHz input is resampled with ``scipy.signal.resample_poly``.
    - Missing, corrupted, empty, too short and silent files raise explicitly.
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio file not found: {audio_path}")

    try:
        data, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    except Exception as exc:  # corrupted or non-audio file
        raise ValueError(f"cannot read audio: {audio_path}") from exc

    if data.shape[0] == 0:
        raise ValueError(f"empty audio: {audio_path}")

    waveform = data.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        # Rational-factor resampling; avoids librosa.resample hangs in this env.
        factor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        waveform = resample_poly(
            waveform,
            TARGET_SAMPLE_RATE // factor,
            int(sample_rate) // factor,
        )

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if not np.isfinite(waveform).all():
        raise ValueError(f"audio contains NaN/Inf: {audio_path}")
    if waveform.size < int(MIN_DURATION_SEC * TARGET_SAMPLE_RATE):
        raise ValueError(
            f"audio too short ({waveform.size / TARGET_SAMPLE_RATE:.2f}s): {audio_path}"
        )
    if float(np.sqrt(np.mean(np.square(waveform)))) < SILENCE_RMS:
        raise ValueError(f"audio is near-silent: {audio_path}")

    return AudioSample(waveform=waveform, sample_rate=TARGET_SAMPLE_RATE)
