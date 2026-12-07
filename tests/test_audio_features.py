"""Tests for audio preprocessing and the 89-dimensional features. Owner: B."""

import numpy as np
import pytest
import soundfile as sf

import audio.feature_extraction as feature_module
from audio.feature_extraction import FEATURE_DIM, extract_features
from audio.preprocessing import TARGET_SAMPLE_RATE, preprocess
from core.schemas import AudioSample


def _write_wav(path, waveform, sample_rate):
    sf.write(path, waveform, sample_rate, subtype="PCM_16")
    return str(path)


def _tone(freq=200.0, seconds=1.0, sample_rate=16000, amplitude=0.5):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_preprocess_mixes_stereo_and_resamples(tmp_path):
    sample_rate = 44100
    mono = _tone(220.0, 1.0, sample_rate)
    stereo = np.stack([mono, mono], axis=1)

    audio = preprocess(_write_wav(tmp_path / "stereo.wav", stereo, sample_rate))

    assert audio.sample_rate == TARGET_SAMPLE_RATE
    assert audio.waveform.ndim == 1
    assert audio.waveform.dtype == np.float32
    assert abs(audio.waveform.size - TARGET_SAMPLE_RATE) <= 32


def test_preprocess_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        preprocess(str(tmp_path / "missing.wav"))


def test_preprocess_rejects_silence(tmp_path):
    silence = np.zeros(TARGET_SAMPLE_RATE, dtype=np.float32)
    with pytest.raises(ValueError):
        preprocess(_write_wav(tmp_path / "silence.wav", silence, TARGET_SAMPLE_RATE))


def test_preprocess_rejects_too_short(tmp_path):
    short = _tone(200.0, 0.05)
    with pytest.raises(ValueError):
        preprocess(_write_wav(tmp_path / "short.wav", short, TARGET_SAMPLE_RATE))


def test_features_shape_and_finite():
    features = extract_features(AudioSample(_tone(200.0, 1.0), TARGET_SAMPLE_RATE))
    assert features.shape == (FEATURE_DIM,)
    assert np.isfinite(features).all()


def test_features_for_silence_are_finite():
    features = extract_features(AudioSample(np.zeros(16000, dtype=np.float32), 16000))
    assert features.shape == (FEATURE_DIM,)
    assert np.isfinite(features).all()


def test_features_for_very_short_audio_are_finite():
    features = extract_features(AudioSample(_tone(200.0, 0.05), 16000))
    assert features.shape == (FEATURE_DIM,)
    assert np.isfinite(features).all()


def test_empty_waveform_rejected():
    with pytest.raises(ValueError):
        extract_features(AudioSample(np.zeros(0, dtype=np.float32), 16000))


def test_mfcc_uses_25ms_frame_window(monkeypatch):
    """The MFCC window must be 400 samples (25 ms), not the 512-point FFT size."""
    captured: dict[str, int] = {}
    original = feature_module.librosa.feature.mfcc

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(feature_module.librosa.feature, "mfcc", spy)
    extract_features(AudioSample(_tone(200.0, 1.0), TARGET_SAMPLE_RATE))

    assert captured["win_length"] == 400
    assert captured["n_fft"] == 512
    assert captured["hop_length"] == 160
