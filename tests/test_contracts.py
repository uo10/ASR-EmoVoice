import numpy as np
from core.schemas import AudioSample, EMOTIONS, EmotionResult


def test_label_order():
    assert EMOTIONS == ("happy", "sad", "angry", "neutral")


def test_audio_default_sample_rate():
    assert AudioSample(np.zeros(160)).sample_rate == 16000


def test_unavailable_modality_contract():
    result = EmotionResult(None, "uncertain", 0.0, 0.0, available=False)
    assert not result.available and result.probabilities is None
