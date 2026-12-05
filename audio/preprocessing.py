"""音频预处理。Owner: B。

统一输出 16 kHz、单声道、float32 波形，供特征提取和模型使用。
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
# 近似全静音的 RMS 阈值（约 -80 dBFS）
SILENCE_RMS = 1e-4


def preprocess(path: str) -> AudioSample:
    """读取音频，统一为 16 kHz 单声道波形。

    - 多声道按通道均值混合为单声道
    - 非 16 kHz 使用 librosa 重采样
    - 文件不存在、损坏、空音频、过短、全静音均显式报错
    """
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"音频不存在: {audio_path}")

    try:
        data, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    except Exception as exc:  # 损坏或非音频文件
        raise ValueError(f"无法读取音频: {audio_path}") from exc

    if data.shape[0] == 0:
        raise ValueError(f"空音频: {audio_path}")

    waveform = data.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        # 用有理数倍重采样，避免 librosa.resample 在当前版本组合下卡死
        factor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        waveform = resample_poly(
            waveform,
            TARGET_SAMPLE_RATE // factor,
            int(sample_rate) // factor,
        )

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if not np.isfinite(waveform).all():
        raise ValueError(f"音频含 NaN/Inf: {audio_path}")
    if waveform.size < int(MIN_DURATION_SEC * TARGET_SAMPLE_RATE):
        raise ValueError(
            f"音频过短（{waveform.size / TARGET_SAMPLE_RATE:.2f}s）: {audio_path}"
        )
    if float(np.sqrt(np.mean(np.square(waveform)))) < SILENCE_RMS:
        raise ValueError(f"音频近似静音: {audio_path}")

    return AudioSample(waveform=waveform, sample_rate=TARGET_SAMPLE_RATE)
