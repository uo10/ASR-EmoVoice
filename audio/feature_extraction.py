"""89-dimensional handcrafted acoustic features. Owner: B.

Dimension order (matches docs/architecture.md):
    MFCC mean+std           26
    delta mean+std          26
    delta-delta mean+std    26
    F0 mean/std/min/max      4  (voiced frames only)
    RMS mean/std/max         3
    ZCR mean/std             2
    pause ratio/mean pause   2
Total 89 dimensions.
"""

from __future__ import annotations

import librosa
import numpy as np

from core.schemas import AudioSample

N_FFT = 512
HOP_LENGTH = 160
FRAME_LENGTH = 400
# YIN needs at least two periods of the lowest F0; 60 Hz at 16 kHz needs ~535 samples.
YIN_FRAME_LENGTH = 535
N_MELS = 40
N_MFCC = 13
F0_MIN = 60.0
F0_MAX = 400.0
FEATURE_DIM = 89

# Silence detection: 10% of the 90th percentile RMS, with an absolute floor.
PAUSE_RATIO = 0.1
PAUSE_FLOOR = 1e-4


def _delta(mfcc: np.ndarray, order: int) -> np.ndarray:
    """Return zeros when there are too few frames to compute deltas."""
    frames = mfcc.shape[1]
    width = min(9, frames if frames % 2 else frames - 1)
    if width < 3:
        return np.zeros_like(mfcc)
    return librosa.feature.delta(mfcc, order=order, width=width)


def _pause_stats(rms: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Return the silent-frame ratio and mean contiguous pause length in seconds."""
    if rms.size == 0:
        return 0.0, 0.0

    threshold = max(PAUSE_FLOOR, PAUSE_RATIO * float(np.percentile(rms, 90)))
    silent = rms < threshold
    ratio = float(silent.mean())

    durations: list[int] = []
    run = 0
    for flag in silent:
        if flag:
            run += 1
        elif run:
            durations.append(run)
            run = 0
    if run:
        durations.append(run)

    mean_pause = float(np.mean(durations)) * HOP_LENGTH / sample_rate if durations else 0.0
    return ratio, mean_pause


def frame_series(audio: AudioSample) -> dict[str, np.ndarray | int]:
    """Return frame-level MFCC, RMS, F0 and ZCR for feature extraction and plots.

    The statistics in :func:`extract_features` are derived from these arrays, so
    the visualisation layer reuses exactly the parameters used at training time.
    """
    waveform = np.asarray(audio.waveform, dtype=np.float32).reshape(-1)
    sample_rate = int(audio.sample_rate)
    if waveform.size == 0:
        raise ValueError("cannot extract features from an empty waveform")

    if waveform.size < N_FFT:
        waveform = np.pad(waveform, (0, N_FFT - waveform.size))

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        win_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=sample_rate / 2,
    )

    rms = librosa.feature.rms(
        y=waveform, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH
    )[0]
    zcr = librosa.feature.zero_crossing_rate(
        waveform, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH
    )[0]

    f0 = librosa.yin(
        waveform,
        fmin=F0_MIN,
        fmax=F0_MAX,
        sr=sample_rate,
        frame_length=YIN_FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )

    frames = min(rms.size, f0.size)
    return {
        "sample_rate": sample_rate,
        "mfcc": mfcc,
        "rms": rms[:frames],
        "f0": f0[:frames],
        "zcr": zcr[:frames],
    }


def extract_features(audio: AudioSample) -> np.ndarray:
    """Extract 89 features from a 16 kHz mono waveform.

    Short clips are zero-padded to one frame; F0 statistics are zero when no
    voiced frame is detected.
    """
    series = frame_series(audio)
    sample_rate = int(series["sample_rate"])
    mfcc = series["mfcc"]
    rms = series["rms"]
    f0 = series["f0"]
    zcr = series["zcr"]

    delta = _delta(mfcc, order=1)
    delta2 = _delta(mfcc, order=2)

    pause_threshold = max(PAUSE_FLOOR, PAUSE_RATIO * float(np.percentile(rms, 90)))
    voiced = f0[rms >= pause_threshold]
    if voiced.size:
        f0_stats = np.array(
            [voiced.mean(), voiced.std(), voiced.min(), voiced.max()], dtype=np.float64
        )
    else:
        f0_stats = np.zeros(4, dtype=np.float64)

    mfcc_stats = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    delta_stats = np.concatenate([delta.mean(axis=1), delta.std(axis=1)])
    delta2_stats = np.concatenate([delta2.mean(axis=1), delta2.std(axis=1)])
    rms_stats = np.array([rms.mean(), rms.std(), rms.max()], dtype=np.float64)
    zcr_stats = np.array([zcr.mean(), zcr.std()], dtype=np.float64)
    pause_stats = np.array(_pause_stats(rms, sample_rate), dtype=np.float64)

    features = np.concatenate(
        [
            mfcc_stats,
            delta_stats,
            delta2_stats,
            f0_stats,
            rms_stats,
            zcr_stats,
            pause_stats,
        ]
    ).astype(np.float64)

    if features.size != FEATURE_DIM:
        raise RuntimeError(
            f"expected {FEATURE_DIM} features, got {features.size}"
        )

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
