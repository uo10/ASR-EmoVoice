"""89 维传统声学特征。Owner: B。

维度顺序（与 docs/architecture.md 一致）：
    MFCC 均值+标准差 26
    Δ   均值+标准差 26
    ΔΔ  均值+标准差 26
    F0  均值/标准差/最小/最大 4（仅统计有声帧）
    RMS 均值/标准差/最大 3
    ZCR 均值/标准差 2
    停顿 静音帧占比/平均静音段时长 2
合计 89 维。
"""

from __future__ import annotations

import librosa
import numpy as np

from core.schemas import AudioSample

N_FFT = 512
HOP_LENGTH = 160
FRAME_LENGTH = 400
# YIN 需要至少两个最低基频周期，60 Hz @16 kHz 约需 535 点
YIN_FRAME_LENGTH = 535
N_MELS = 40
N_MFCC = 13
F0_MIN = 60.0
F0_MAX = 400.0
FEATURE_DIM = 89

# 静音判定：取 RMS 的 90 分位的 10%，并设绝对下限
PAUSE_RATIO = 0.1
PAUSE_FLOOR = 1e-4


def _delta(mfcc: np.ndarray, order: int) -> np.ndarray:
    """帧数不足时返回零，避免短音频触发窗口越界。"""
    frames = mfcc.shape[1]
    width = min(9, frames if frames % 2 else frames - 1)
    if width < 3:
        return np.zeros_like(mfcc)
    return librosa.feature.delta(mfcc, order=order, width=width)


def _pause_stats(rms: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """返回静音帧占比与平均连续静音段时长（秒）。"""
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


def extract_features(audio: AudioSample) -> np.ndarray:
    """从 16 kHz 单声道波形提取 89 维特征。

    短音频会自动补零到一帧；无有声帧时 F0 四个统计量置零。
    """
    waveform = np.asarray(audio.waveform, dtype=np.float32).reshape(-1)
    sample_rate = int(audio.sample_rate)
    if waveform.size == 0:
        raise ValueError("空波形无法提取特征")

    if waveform.size < N_FFT:
        waveform = np.pad(waveform, (0, N_FFT - waveform.size))

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=sample_rate / 2,
    )
    delta = _delta(mfcc, order=1)
    delta2 = _delta(mfcc, order=2)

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
    rms, f0 = rms[:frames], f0[:frames]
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
        raise RuntimeError(f"特征维度应为 {FEATURE_DIM}，实际 {features.size}")

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
