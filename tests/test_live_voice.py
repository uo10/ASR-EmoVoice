"""Regression checks for the desktop voice test, without model weights."""

import numpy as np
import pytest

from client.tests.live_voice import validate_analysis
from core.pipeline import unavailable_emotion
from core.schemas import DATASET_LABELS, EmotionResult
from fusion.conflict_detection import mark_uncertain
from fusion.static_fusion import fuse_emotions
from interaction.speech import _wire_result


def analysis(*, missing=False, rejected=False):
    happy, sad = np.eye(len(DATASET_LABELS))[:2]
    text = EmotionResult(happy, "happy", 1.0, 0.5)
    audio = unavailable_emotion() if missing else EmotionResult(sad, "sad", 1.0, 1.0)
    fusion = fuse_emotions(audio, text, alpha=0.4)
    return {
        "labels": list(DATASET_LABELS),
        "semantic": _wire_result(text),
        "acoustic": _wire_result(audio),
        "fusion": _wire_result(mark_uncertain(fusion) if rejected else fusion),
    }


@pytest.mark.parametrize("rejected", [False, True])
def test_dual_predictions_keep_distribution(rejected):
    validate_analysis(analysis(rejected=rejected), require_both=True)


def test_fallback_requires_explicitly_permissive_mode():
    result = analysis(missing=True)
    validate_analysis(result, require_both=False)
    with pytest.raises(AssertionError, match="HuBERT"):
        validate_analysis(result, require_both=True)


@pytest.mark.parametrize("branch, key, value", [
    ("semantic", "available", False),
    ("semantic", "confidence", 0.4),
    ("acoustic", "label", "happy"),
    ("acoustic", "probabilities", [0.5, 0.5]),
    ("fusion", "conflict_score", 0),
    ("fusion", "text_weight", 0.2),
    ("fusion", "confidence", 0.8),
])
def test_invalid_analysis_fails(branch, key, value):
    result = analysis()
    result[branch][key] = value
    with pytest.raises((AssertionError, ValueError)):
        validate_analysis(result, require_both=True)


def test_weights_must_explain_fused_probabilities():
    result = analysis()
    result["fusion"].update(acoustic_weight=0.6, text_weight=0.4)
    with pytest.raises(AssertionError):
        validate_analysis(result, require_both=True)
