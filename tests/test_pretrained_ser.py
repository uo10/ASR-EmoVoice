"""Tests for the emotion2vec+ backend score mapping. Owner: B."""

import numpy as np
import pytest

import acoustic.pretrained_ser as module
from core.schemas import DATASET_LABELS, AudioSample

NATIVE_LABELS = [
    "生气/angry",
    "厌恶/disgusted",
    "恐惧/fearful",
    "开心/happy",
    "中立/neutral",
    "其他/other",
    "难过/sad",
    "吃惊/surprised",
    "<unk>",
]


class _FakeModel:
    def __init__(self, scores):
        self.scores = scores

    def generate(self, **kwargs):
        return [{"labels": NATIVE_LABELS, "scores": self.scores}]


def _predict_with(monkeypatch, scores):
    monkeypatch.setattr(module, "load_model", lambda *args, **kwargs: _FakeModel(scores))
    audio = AudioSample(np.zeros(1600, dtype=np.float32), 16000)
    return module.predict_acoustic(audio)


def test_known_top_label_returns_seven_class_distribution(monkeypatch):
    scores = [0.02, 0.01, 0.01, 0.05, 0.88, 0.005, 0.01, 0.015, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.label == "neutral"
    assert result.probabilities is not None
    assert result.probabilities.shape == (len(DATASET_LABELS),)
    assert abs(float(result.probabilities.sum()) - 1.0) < 1e-6
    assert result.quality == pytest.approx(0.995)
    assert result.confidence == pytest.approx(0.995)


def test_scores_follow_shared_label_order(monkeypatch):
    happy_index = DATASET_LABELS.index("happy")
    scores = [0.001, 0.001, 0.001, 0.95, 0.01, 0.001, 0.001, 0.034, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.label == "happy"
    assert int(np.argmax(result.probabilities)) == happy_index
    assert result.confidence == pytest.approx(0.998)  # known mass, ``other`` excluded


def test_confidence_is_known_mass_not_renormalized_top1(monkeypatch):
    # Native happy 0.55 with 0.35 outside the shared labels: renormalized happy
    # becomes 0.85, which must not be reported as confidence.
    scores = [0.02, 0.02, 0.02, 0.55, 0.02, 0.35, 0.01, 0.01, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.label == "happy"
    assert result.probabilities[DATASET_LABELS.index("happy")] == pytest.approx(0.55 / 0.65)
    assert result.confidence == pytest.approx(0.65)
    assert result.quality == pytest.approx(0.65)


def test_other_top_label_is_reported_unavailable(monkeypatch):
    scores = [0.01, 0.01, 0.01, 0.01, 0.02, 0.93, 0.005, 0.005, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is False
    assert result.probabilities is None
    assert result.label == "uncertain"
    assert result.confidence == 0.0


def test_unknown_top_label_is_reported_unavailable(monkeypatch):
    scores = [0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.992]

    result = _predict_with(monkeypatch, scores)

    assert result.available is False
    assert result.probabilities is None
    assert result.label == "uncertain"
    assert result.confidence == 0.0
