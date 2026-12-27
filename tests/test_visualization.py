"""Tests for the acoustic visualisation payload."""

from __future__ import annotations

import json

import numpy as np
import pytest

from acoustic.visualization import (
    CONTRACT_VERSION,
    chart_payload,
    distribution_chart,
    f0_chart,
    mfcc_chart,
    rms_chart,
    waveform_chart,
)
from core.schemas import DATASET_LABELS, AudioSample, EmotionResult


def tone(seconds: float = 1.0, frequency: float = 220.0) -> AudioSample:
    sample_rate = 16000
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    waveform = (0.3 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    return AudioSample(waveform, sample_rate)


def emotion(label: str = "happy") -> EmotionResult:
    probabilities = np.full(len(DATASET_LABELS), 0.1 / (len(DATASET_LABELS) - 1))
    probabilities[DATASET_LABELS.index(label)] = 0.9
    return EmotionResult(probabilities, label, float(probabilities.max()), 1.5)


def test_waveform_is_bounded_and_finite():
    chart = waveform_chart(tone(), max_points=120)

    assert len(chart["t_ms"]) == len(chart["amplitude"]) <= 120
    assert chart["duration_ms"] == pytest.approx(1000.0, abs=1.0)
    assert all(np.isfinite(chart["amplitude"]))
    assert all(a <= b for a, b in zip(chart["t_ms"], chart["t_ms"][1:]))


def test_mfcc_heatmap_shape():
    chart = mfcc_chart(tone(), max_frames=50)

    assert chart["n_mfcc"] == 13
    assert len(chart["values"]) == len(chart["t_ms"]) <= 50
    assert all(len(frame) == 13 for frame in chart["values"])
    assert all(np.isfinite(value) for frame in chart["values"] for value in frame)


def test_rms_and_f0_series_align():
    audio = tone()
    rms = rms_chart(audio, max_points=40)
    f0 = f0_chart(audio, max_points=40)

    assert len(rms["t_ms"]) == len(rms["rms"]) == len(f0["t_ms"]) == len(f0["f0_hz"])
    assert len(f0["voiced"]) == len(f0["f0_hz"])
    assert all(np.isfinite(rms["rms"])) and all(np.isfinite(f0["f0_hz"]))
    assert any(f0["voiced"])
    voiced_values = [value for value, flag in zip(f0["f0_hz"], f0["voiced"]) if flag]
    assert 180.0 < float(np.median(voiced_values)) < 260.0


def test_distribution_matches_contract():
    chart = distribution_chart(emotion("angry"))

    assert chart["labels"] == list(DATASET_LABELS)
    assert len(chart["probabilities"]) == len(DATASET_LABELS)
    assert sum(chart["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert chart["label"] == "angry"
    assert chart["available"] is True


def test_rejected_result_has_no_probabilities():
    result = EmotionResult(None, "uncertain", 0.0, 0.0, available=False)

    chart = distribution_chart(result)

    assert chart["probabilities"] is None
    assert chart["available"] is False


def test_empty_audio_is_rejected():
    empty = AudioSample(np.array([], dtype=np.float32), 16000)

    with pytest.raises(ValueError, match="empty waveform"):
        chart_payload(empty)


def test_full_payload_is_strict_json():
    payload = chart_payload(tone(), emotion("sad"), max_points=100, max_frames=30)

    assert payload["contract_version"] == CONTRACT_VERSION
    assert set(payload) >= {"meta", "waveform", "mfcc", "rms", "f0", "distribution"}
    text = json.dumps(payload, allow_nan=False)
    assert len(text) > 0
