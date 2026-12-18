"""Tests for fixed-weight fusion. Owner: A.

Covers the A1-03 acceptance criteria: exact values for alpha 0/0.5/1, identical
distributions, ties, invalid vectors, single and double modality loss, absence of
NaN, and legal weights.
"""

import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    EmotionResult,
    validate_distribution,
)
from fusion.static_fusion import DEFAULT_ACOUSTIC_WEIGHT, fuse_emotions
from fusion.conflict_detection import JS_MAX, js_divergence


def make_result(probabilities, *, available: bool = True, latency_ms: float = 0.0):
    """Build an EmotionResult, using the unavailable contract when requested."""
    if not available:
        return EmotionResult(
            probabilities=None,
            label=UNCERTAIN_LABEL,
            confidence=0.0,
            latency_ms=latency_ms,
            available=False,
        )
    vector = np.asarray(probabilities, dtype=np.float64)
    return EmotionResult(
        probabilities=vector,
        label=DATASET_LABELS[int(np.argmax(vector))],
        confidence=float(np.max(vector)),
        latency_ms=latency_ms,
        available=True,
    )


def one_hot(label: str) -> np.ndarray:
    vector = np.zeros(NUM_CLASSES, dtype=np.float64)
    vector[DATASET_LABELS.index(label)] = 1.0
    return vector


def uniform() -> np.ndarray:
    return np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)


def fused_vector(result) -> np.ndarray:
    """Return the fused distribution, asserting it is present.

    ``FusionResult.probabilities`` is typed ``ndarray | None`` because the
    both-branches-failed case carries no distribution. Tests that expect a
    distribution narrow the type here instead of repeating the assertion.
    """
    assert result.probabilities is not None
    return result.probabilities


# --- exact fixed-weight values --------------------------------------------


def test_alpha_zero_returns_text_branch():
    acoustic = make_result(one_hot("happy"))
    text = make_result(one_hot("sad"))

    fused = fuse_emotions(acoustic, text, alpha=0.0)

    assert np.allclose(fused_vector(fused), one_hot("sad"))
    assert fused.label == "sad"
    assert fused.acoustic_weight == 0.0
    assert fused.text_weight == 1.0


def test_alpha_one_returns_acoustic_branch():
    acoustic = make_result(one_hot("happy"))
    text = make_result(one_hot("sad"))

    fused = fuse_emotions(acoustic, text, alpha=1.0)

    assert np.allclose(fused_vector(fused), one_hot("happy"))
    assert fused.label == "happy"
    assert fused.acoustic_weight == 1.0
    assert fused.text_weight == 0.0


def test_alpha_half_is_exact_mean():
    acoustic = make_result(one_hot("happy"))
    text = make_result(one_hot("sad"))

    fused = fuse_emotions(acoustic, text, alpha=0.5)

    expected = 0.5 * one_hot("happy") + 0.5 * one_hot("sad")
    assert np.allclose(fused_vector(fused), expected)
    assert fused.acoustic_weight == 0.5
    assert fused.text_weight == 0.5


def test_default_weight_is_half():
    assert DEFAULT_ACOUSTIC_WEIGHT == 0.5
    acoustic = make_result(one_hot("angry"))
    text = make_result(one_hot("neutral"))

    assert np.allclose(
        fused_vector(fuse_emotions(acoustic, text)),
        fused_vector(fuse_emotions(acoustic, text, alpha=0.5)),
    )


@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
def test_fused_vector_stays_a_valid_distribution(alpha):
    acoustic = make_result(uniform())
    text = make_result(one_hot("fearful"))

    fused = fuse_emotions(acoustic, text, alpha=alpha)

    validate_distribution(fused_vector(fused))
    assert fused_vector(fused).shape == (NUM_CLASSES,)
    assert np.isfinite(fused_vector(fused)).all()
    assert fused.acoustic_weight + fused.text_weight == pytest.approx(1.0)


# --- identical distributions ----------------------------------------------


def test_identical_branches_return_same_distribution():
    distribution = np.array([0.1, 0.2, 0.05, 0.3, 0.1, 0.15, 0.1])
    validate_distribution(distribution)

    fused = fuse_emotions(
        make_result(distribution), make_result(distribution), alpha=0.3
    )

    assert np.allclose(fused_vector(fused), distribution)
    assert fused.label == DATASET_LABELS[int(np.argmax(distribution))]


def test_uniform_branches_stay_uniform():
    fused = fuse_emotions(make_result(uniform()), make_result(uniform()), alpha=0.7)

    assert np.allclose(fused_vector(fused), uniform())
    assert fused.confidence == pytest.approx(1.0 / NUM_CLASSES)


# --- ties and label mapping ------------------------------------------------


def test_tie_resolves_to_earliest_label():
    acoustic = make_result(one_hot("surprised"))
    text = make_result(one_hot("fearful"))

    fused = fuse_emotions(acoustic, text, alpha=0.5)

    # surprised precedes fearful in DATASET_LABELS, so the tie goes to surprised.
    assert DATASET_LABELS.index("surprised") < DATASET_LABELS.index("fearful")
    assert fused.label == "surprised"


def test_label_matches_argmax_of_fused_vector():
    acoustic = make_result(one_hot("disgusted"))
    text = make_result(one_hot("happy"))

    fused = fuse_emotions(acoustic, text, alpha=0.8)

    assert fused.label == DATASET_LABELS[int(np.argmax(fused_vector(fused)))]
    assert fused.confidence == pytest.approx(float(np.max(fused_vector(fused))))


def test_all_seven_labels_reachable_through_fusion():
    for label in DATASET_LABELS:
        fused = fuse_emotions(
            make_result(one_hot(label)), make_result(uniform()), alpha=1.0
        )
        assert fused.label == label


# --- single modality -------------------------------------------------------


def test_missing_text_uses_acoustic_only():
    acoustic = make_result(one_hot("happy"))
    text = make_result(None, available=False)

    fused = fuse_emotions(acoustic, text, alpha=0.5)

    assert np.allclose(fused_vector(fused), one_hot("happy"))
    assert fused.label == "happy"
    assert fused.acoustic_weight == 1.0
    assert fused.text_weight == 0.0
    assert fused.is_uncertain is False


def test_missing_acoustic_uses_text_only():
    acoustic = make_result(None, available=False)
    text = make_result(one_hot("sad"))

    fused = fuse_emotions(acoustic, text, alpha=0.5)

    assert np.allclose(fused_vector(fused), one_hot("sad"))
    assert fused.label == "sad"
    assert fused.acoustic_weight == 0.0
    assert fused.text_weight == 1.0
    assert fused.is_uncertain is False


def test_single_branch_ignores_alpha():
    # A lone branch must take full weight regardless of the requested alpha.
    acoustic = make_result(one_hot("angry"))
    text = make_result(None, available=False)

    for alpha in (0.0, 0.5, 1.0):
        fused = fuse_emotions(acoustic, text, alpha=alpha)
        assert fused.acoustic_weight == 1.0
        assert fused.text_weight == 0.0


# --- both modalities missing ----------------------------------------------


def test_both_missing_returns_uncertain_without_distribution():
    fused = fuse_emotions(
        make_result(None, available=False), make_result(None, available=False)
    )

    assert fused.probabilities is None
    assert fused.label == UNCERTAIN_LABEL
    assert fused.confidence == 0.0
    assert fused.is_uncertain is True
    assert fused.acoustic_weight == 0.0
    assert fused.text_weight == 0.0


def test_both_missing_does_not_fabricate_uniform_distribution():
    fused = fuse_emotions(
        make_result(None, available=False), make_result(None, available=False)
    )

    # No distribution at all, rather than a uniform placeholder that would look
    # like a real prediction downstream.
    assert fused.probabilities is None
    assert fused.is_uncertain is True


# --- invalid inputs --------------------------------------------------------


@pytest.mark.parametrize("alpha", [-0.01, 1.01, 2.0, -1.0])
def test_alpha_outside_unit_interval_is_rejected(alpha):
    with pytest.raises(ValueError):
        fuse_emotions(make_result(uniform()), make_result(uniform()), alpha=alpha)


@pytest.mark.parametrize("alpha", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_alpha_is_rejected(alpha):
    with pytest.raises(ValueError):
        fuse_emotions(make_result(uniform()), make_result(uniform()), alpha=alpha)


def test_four_class_vector_is_rejected():
    four = np.full(4, 0.25)

    with pytest.raises(ValueError):
        fuse_emotions(make_result(four), make_result(uniform()))


def test_unnormalised_vector_is_rejected():
    bad = np.full(NUM_CLASSES, 0.2)  # sums to 1.4

    with pytest.raises(ValueError):
        fuse_emotions(make_result(bad), make_result(uniform()))


def test_negative_probability_is_rejected():
    bad = uniform().copy()
    bad[0] = -0.05
    bad[1] += 0.05

    with pytest.raises(ValueError):
        fuse_emotions(make_result(bad), make_result(uniform()))


def test_nan_probability_is_rejected():
    bad = uniform().copy()
    bad[2] = np.nan

    with pytest.raises(ValueError):
        fuse_emotions(make_result(bad), make_result(uniform()))


def test_available_with_none_probabilities_is_rejected():
    # available=True but probabilities=None is an inconsistent state.
    broken = EmotionResult(None, "happy", 0.9, 0.0, available=True)

    with pytest.raises(ValueError):
        fuse_emotions(broken, make_result(uniform()))


# --- output hygiene --------------------------------------------------------


def test_no_nan_or_inf_in_output_for_extreme_distributions():
    near_one = np.zeros(NUM_CLASSES)
    near_one[0] = 1.0 - 1e-12
    near_one[1] = 1e-12

    fused = fuse_emotions(make_result(near_one), make_result(uniform()), alpha=0.5)

    assert np.isfinite(fused_vector(fused)).all()
    assert np.isfinite(fused.confidence)


def test_weights_are_legal_for_all_valid_alpha():
    for alpha in np.linspace(0.0, 1.0, 11):
        fused = fuse_emotions(make_result(uniform()), make_result(uniform()), alpha=alpha)
        assert 0.0 <= fused.acoustic_weight <= 1.0
        assert 0.0 <= fused.text_weight <= 1.0
        assert fused.acoustic_weight + fused.text_weight == pytest.approx(1.0)


def test_conflict_score_is_zero_for_identical_branches():
    # Two identical distributions cannot disagree, so JS is exactly 0.
    fused = fuse_emotions(make_result(uniform()), make_result(uniform()))

    assert fused.conflict_score == pytest.approx(0.0, abs=1e-12)


def test_conflict_score_is_computed_for_two_branch_fusion():
    fused = fuse_emotions(make_result(uniform()), make_result(one_hot("happy")))

    # Uniform vs one-hot is a real disagreement; the value must be positive and
    # within the JS range.
    assert 0.0 < fused.conflict_score
    assert fused.conflict_score <= JS_MAX


def test_conflict_score_matches_js_divergence():
    acoustic = np.array([0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0])
    text = one_hot("angry")

    fused = fuse_emotions(make_result(acoustic), make_result(text))

    assert fused.conflict_score == pytest.approx(js_divergence(acoustic, text))


def test_inputs_are_not_mutated():
    acoustic_vector = one_hot("happy")
    text_vector = one_hot("sad")
    acoustic_copy = acoustic_vector.copy()
    text_copy = text_vector.copy()

    fuse_emotions(make_result(acoustic_vector), make_result(text_vector), alpha=0.4)

    assert np.array_equal(acoustic_vector, acoustic_copy)
    assert np.array_equal(text_vector, text_copy)
