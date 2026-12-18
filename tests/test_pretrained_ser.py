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
    # Native neutral is 0.88 of the original nine-class distribution, and
    # confidence reports that native value rather than 0.88/0.995.
    assert result.confidence == pytest.approx(0.88)


def test_scores_follow_shared_label_order(monkeypatch):
    happy_index = DATASET_LABELS.index("happy")
    scores = [0.001, 0.001, 0.001, 0.95, 0.01, 0.001, 0.001, 0.034, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.label == "happy"
    assert int(np.argmax(result.probabilities)) == happy_index
    assert result.confidence == pytest.approx(0.95)  # native happy, not 0.95/0.999


def test_confidence_is_native_top_label_not_renormalized(monkeypatch):
    # Native happy 0.55 with 0.35 outside the shared labels: renormalized happy
    # becomes 0.846, which must not be reported as confidence.
    scores = [0.02, 0.02, 0.02, 0.55, 0.02, 0.35, 0.01, 0.01, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.label == "happy"
    assert result.probabilities[DATASET_LABELS.index("happy")] == pytest.approx(0.55 / 0.65)
    assert result.confidence == pytest.approx(0.55)
    # Quality keeps the coverage meaning, so the two failure modes stay apart.
    assert result.quality == pytest.approx(0.65)


def test_confidence_equals_known_mass_times_top_probability(monkeypatch):
    # The defining identity: confidence == known_mass * max(probabilities).
    scores = [0.02, 0.02, 0.02, 0.55, 0.02, 0.35, 0.01, 0.01, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.probabilities is not None
    known_mass = float(result.probabilities.max()) * result.quality
    assert result.confidence == pytest.approx(known_mass)
    assert result.confidence == pytest.approx(float(result.probabilities.max()) * result.quality)


def test_uniform_inside_seven_classes_does_not_report_high_confidence(monkeypatch):
    # Almost all native mass is inside the seven labels but spread evenly, so
    # known_mass alone would report ~0.99 for a prediction with no winner.
    scores = [0.14, 0.14, 0.14, 0.15, 0.14, 0.01, 0.14, 0.14, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.quality == pytest.approx(0.99)
    # confidence tracks the top class (0.15), not the coverage (0.99).
    assert result.confidence == pytest.approx(0.15)
    assert result.confidence < 0.2


def test_pure_seven_class_backend_matches_max_probability(monkeypatch):
    # With no mass outside the seven labels, known_mass is 1 and confidence
    # must reduce to the contract's original "maximum probability".
    scores = [0.01, 0.02, 0.01, 0.80, 0.05, 0.0, 0.03, 0.08, 0.0]

    result = _predict_with(monkeypatch, scores)

    assert result.available is True
    assert result.quality == pytest.approx(1.0)
    assert result.probabilities is not None
    assert result.confidence == pytest.approx(float(result.probabilities.max()))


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
