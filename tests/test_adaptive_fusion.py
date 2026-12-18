"""Tests for entropy-weighted adaptive fusion. Owner: A.

Covers the A2-01 acceptance criteria: uniform (1/7) and one-hot branches over
all seven labels including the three added in the seven-class migration, the
``ln 7`` normalisation denominator, equal confidences, confidence changes, the
epsilon boundary, exchanging the two modalities, and agreement with a
hand-computed example. The shared distribution contract and the degradation
rules are checked here too, since they are what the rest of the pipeline relies
on.
"""

import math

import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    EmotionResult,
    validate_distribution,
)
from fusion.adaptive_fusion import (
    DEFAULT_EPSILON,
    adaptive_alpha,
    entropy_confidence,
    fuse_emotions,
)
from fusion.conflict_detection import JS_MAX

# Labels introduced by the seven-class migration, relative to the old four-class
# contract. They must behave exactly like the original classes.
NEW_LABELS = ("surprised", "disgusted", "fearful")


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
    """Return the fused distribution, asserting it is present."""
    assert result.probabilities is not None
    return result.probabilities


# --- normalised entropy confidence ----------------------------------------


def test_constant_epsilon_is_the_documented_value():
    assert DEFAULT_EPSILON == 1e-6


def test_uniform_distribution_has_zero_confidence():
    # Entropy is ln(7) for the seven-class uniform distribution, so C = 0.
    assert entropy_confidence(uniform()) == pytest.approx(0.0, abs=1e-12)


def test_one_hot_distribution_has_full_confidence():
    for label in DATASET_LABELS:
        assert entropy_confidence(one_hot(label)) == pytest.approx(1.0, abs=1e-12)


def test_newly_added_labels_reach_full_confidence():
    # surprised / disgusted / fearful must be ordinary classes, not special cases.
    for label in NEW_LABELS:
        assert entropy_confidence(one_hot(label)) == pytest.approx(1.0, abs=1e-12)
        fused = fuse_emotions(make_result(one_hot(label)), make_result(uniform()))
        assert fused.label == label


def test_denominator_is_ln_seven_not_ln_four():
    # A vector with entropy ln(4) would have confidence 1 - ln4/ln7 under the
    # seven-class contract. Under the stale four-class contract it would be 0.
    # Two equally likely classes give entropy ln(2) regardless of class count.
    two = np.zeros(NUM_CLASSES)
    two[0] = 0.5
    two[1] = 0.5

    expected = 1.0 - math.log(2) / math.log(NUM_CLASSES)

    assert entropy_confidence(two) == pytest.approx(expected)
    # Sanity check that the two denominators really differ.
    assert expected != pytest.approx(1.0 - math.log(2) / math.log(4))


def test_confidence_matches_hand_computed_entropy():
    distribution = np.array([0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0])
    validate_distribution(distribution)

    entropy = -(
        0.5 * math.log(0.5)
        + 0.25 * math.log(0.25)
        + 0.125 * math.log(0.125)
        + 0.125 * math.log(0.125)
    )
    expected = 1.0 - entropy / math.log(7)

    assert entropy_confidence(distribution) == pytest.approx(expected)


def test_zero_probabilities_do_not_produce_nan():
    # 0 * ln(0) must be defined as 0, not NaN.
    distribution = np.zeros(NUM_CLASSES)
    distribution[0] = 1.0

    assert not math.isnan(entropy_confidence(distribution))


def test_confidence_is_clipped_into_the_unit_interval():
    # A distribution sitting on the tolerance boundary can push the raw value a
    # few ulps outside [0, 1]; the result must still be a legal weight.
    boundary = np.full(NUM_CLASSES, (1.0 - 1e-6) / NUM_CLASSES)
    boundary[0] += 1e-6
    validate_distribution(boundary)

    confidence = entropy_confidence(boundary)

    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize(
    "bad_vector",
    [
        np.full(4, 0.25),  # previous four-class contract
        np.full(NUM_CLASSES, 0.2),  # sums to 1.4
        np.full(NUM_CLASSES, -1.0),  # negative
    ],
)
def test_entropy_confidence_rejects_invalid_distributions(bad_vector):
    with pytest.raises(ValueError):
        entropy_confidence(bad_vector)


# --- the alpha formula ----------------------------------------------------


def test_equal_confidence_gives_equal_weight():
    # Both branches fully confident: alpha = (1+e)/(1+1+2e) = 0.5.
    alpha = adaptive_alpha(make_result(one_hot("happy")), make_result(one_hot("sad")))

    assert alpha == pytest.approx(0.5)


def test_both_branches_uniform_give_equal_weight():
    # Both confidences are 0, so the epsilon terms cancel to 0.5.
    alpha = adaptive_alpha(make_result(uniform()), make_result(uniform()))

    assert alpha == pytest.approx(0.5)


def test_confident_acoustic_dominates_an_uncertain_text_branch():
    alpha = adaptive_alpha(make_result(one_hot("happy")), make_result(uniform()))

    # (1 + e) / (1 + 0 + 2e) -> just above 0.5, and far from the text side.
    assert alpha > 0.9
    assert alpha == pytest.approx((1.0 + DEFAULT_EPSILON) / (1.0 + 2.0 * DEFAULT_EPSILON))


def test_confident_text_dominates_an_uncertain_acoustic_branch():
    alpha = adaptive_alpha(make_result(uniform()), make_result(one_hot("sad")))

    assert alpha < 0.1


def test_alpha_matches_hand_computed_example():
    # C(P_a) = 1 - ln2/ln7, C(P_t) = 0.
    two = np.zeros(NUM_CLASSES)
    two[0] = 0.5
    two[1] = 0.5
    confidence = 1.0 - math.log(2) / math.log(7)

    alpha = adaptive_alpha(make_result(two), make_result(uniform()))

    expected = (confidence + DEFAULT_EPSILON) / (confidence + 2.0 * DEFAULT_EPSILON)
    assert alpha == pytest.approx(expected)


def test_alpha_rises_monotonically_with_acoustic_confidence():
    text = make_result(uniform())
    previous = -1.0

    # Sweep from uniform to one-hot on the acoustic side.
    for sharpness in (0.0, 0.25, 0.5, 0.75, 1.0):
        acoustic_vector = (1.0 - sharpness) * uniform() + sharpness * one_hot("happy")
        alpha = adaptive_alpha(make_result(acoustic_vector), text)
        assert alpha > previous
        previous = alpha


def test_exchanging_modalities_inverts_the_weight():
    acoustic = make_result(one_hot("happy"))
    text = make_result(uniform())

    forward = adaptive_alpha(acoustic, text)
    backward = adaptive_alpha(text, acoustic)

    assert forward + backward == pytest.approx(1.0)


def test_exchanging_modalities_swaps_the_fused_distribution():
    acoustic = make_result(one_hot("happy"))
    text = make_result(one_hot("sad"))

    forward = fuse_emotions(acoustic, text)
    backward = fuse_emotions(text, acoustic)

    assert np.allclose(fused_vector(forward), fused_vector(backward))
    assert forward.acoustic_weight == pytest.approx(backward.text_weight)


@pytest.mark.parametrize("epsilon", [1e-12, 1e-9, 1e-6, 1e-3, 0.1, 1.0])
def test_alpha_stays_legal_for_every_positive_epsilon(epsilon):
    alpha = adaptive_alpha(
        make_result(uniform()), make_result(one_hot("fearful")), epsilon=epsilon
    )

    assert 0.0 <= alpha <= 1.0


def test_larger_epsilon_pulls_the_weight_towards_equal():
    acoustic = make_result(one_hot("happy"))
    text = make_result(uniform())

    sharp = adaptive_alpha(acoustic, text, epsilon=1e-9)
    smooth = adaptive_alpha(acoustic, text, epsilon=0.5)

    assert sharp > smooth
    assert smooth > 0.5


@pytest.mark.parametrize("epsilon", [0.0, -1e-6, -1.0, float("nan"), float("inf")])
def test_invalid_epsilon_is_rejected(epsilon):
    with pytest.raises(ValueError):
        adaptive_alpha(
            make_result(uniform()), make_result(uniform()), epsilon=epsilon
        )
    with pytest.raises(ValueError):
        fuse_emotions(make_result(uniform()), make_result(uniform()), epsilon=epsilon)


# --- the fused result -----------------------------------------------------


def test_uniform_and_one_hot_fuse_towards_the_confident_branch():
    fused = fuse_emotions(make_result(uniform()), make_result(one_hot("angry")))

    # The text branch is fully confident, so it dominates but does not erase
    # the acoustic evidence entirely.
    assert fused.label == "angry"
    assert fused.acoustic_weight < 0.5
    assert fused.text_weight > 0.5
    assert fused.acoustic_weight + fused.text_weight == pytest.approx(1.0)


def test_both_uniform_stays_uniform():
    fused = fuse_emotions(make_result(uniform()), make_result(uniform()))

    assert np.allclose(fused_vector(fused), uniform())
    assert fused.confidence == pytest.approx(1.0 / NUM_CLASSES)
    assert fused.acoustic_weight == pytest.approx(0.5)


def test_both_one_hot_different_labels_ties_to_earliest():
    fused = fuse_emotions(make_result(one_hot("surprised")), make_result(one_hot("fearful")))

    assert DATASET_LABELS.index("surprised") < DATASET_LABELS.index("fearful")
    assert fused.label == "surprised"


def test_identical_branches_return_the_same_distribution():
    distribution = np.array([0.1, 0.2, 0.05, 0.3, 0.1, 0.15, 0.1])
    validate_distribution(distribution)

    fused = fuse_emotions(make_result(distribution), make_result(distribution))

    assert np.allclose(fused_vector(fused), distribution)
    assert fused.acoustic_weight == pytest.approx(0.5)


@pytest.mark.parametrize("label", DATASET_LABELS)
def test_every_label_is_reachable(label):
    fused = fuse_emotions(make_result(one_hot(label)), make_result(uniform()))

    assert fused.label == label
    assert fused.label == DATASET_LABELS[int(np.argmax(fused_vector(fused)))]


def test_output_is_a_valid_distribution_with_legal_weights():
    fused = fuse_emotions(
        make_result(np.array([0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0])),
        make_result(uniform()),
    )

    validate_distribution(fused_vector(fused))
    assert np.isfinite(fused_vector(fused)).all()
    assert 0.0 <= fused.acoustic_weight <= 1.0
    assert 0.0 <= fused.text_weight <= 1.0
    assert fused.acoustic_weight + fused.text_weight == pytest.approx(1.0)
    assert fused.confidence == pytest.approx(float(np.max(fused_vector(fused))))
    assert fused.is_uncertain is False


def test_no_nan_for_extreme_distributions():
    near_one = np.zeros(NUM_CLASSES)
    near_one[0] = 1.0 - 1e-12
    near_one[1] = 1e-12

    fused = fuse_emotions(make_result(near_one), make_result(uniform()))

    assert np.isfinite(fused_vector(fused)).all()
    assert math.isfinite(fused.confidence)
    assert math.isfinite(fused.acoustic_weight)


def test_inputs_are_not_mutated():
    acoustic_vector = one_hot("happy")
    text_vector = uniform()
    acoustic_copy = acoustic_vector.copy()
    text_copy = text_vector.copy()

    fuse_emotions(make_result(acoustic_vector), make_result(text_vector))

    assert np.array_equal(acoustic_vector, acoustic_copy)
    assert np.array_equal(text_vector, text_copy)


# --- degradation rules ----------------------------------------------------


def test_missing_text_uses_acoustic_only():
    fused = fuse_emotions(make_result(one_hot("happy")), make_result(None, available=False))

    assert np.allclose(fused_vector(fused), one_hot("happy"))
    assert fused.acoustic_weight == 1.0
    assert fused.text_weight == 0.0
    assert fused.is_uncertain is False


def test_missing_acoustic_uses_text_only():
    fused = fuse_emotions(make_result(None, available=False), make_result(one_hot("sad")))

    assert np.allclose(fused_vector(fused), one_hot("sad"))
    assert fused.acoustic_weight == 0.0
    assert fused.text_weight == 1.0
    assert fused.is_uncertain is False


def test_single_branch_ignores_the_adaptive_weight():
    # A lone branch takes full weight even if its confidence would normally
    # split the weight with the other side.
    fused = fuse_emotions(make_result(uniform()), make_result(None, available=False))

    assert fused.acoustic_weight == 1.0
    assert fused.text_weight == 0.0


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


def test_both_missing_does_not_fabricate_a_uniform_distribution():
    fused = fuse_emotions(
        make_result(None, available=False), make_result(None, available=False)
    )

    assert fused.probabilities is None


def test_adaptive_alpha_rejects_a_missing_branch():
    with pytest.raises(ValueError):
        adaptive_alpha(make_result(uniform()), make_result(None, available=False))


def test_available_with_none_probabilities_is_rejected():
    broken = EmotionResult(None, "happy", 0.9, 0.0, available=True)

    with pytest.raises(ValueError):
        fuse_emotions(broken, make_result(uniform()))


def test_conflict_score_is_computed_for_two_branch_fusion():
    # Both branches contributed, so the JS score is real, not a placeholder.
    fused = fuse_emotions(make_result(uniform()), make_result(one_hot("happy")))

    assert 0.0 < fused.conflict_score
    assert fused.conflict_score <= JS_MAX


def test_conflict_score_is_zero_for_identical_branches():
    fused = fuse_emotions(make_result(uniform()), make_result(uniform()))

    assert fused.conflict_score == pytest.approx(0.0, abs=1e-12)


def test_conflict_score_stays_zero_for_single_branch():
    # With one branch missing there is nothing to compare, so the score keeps
    # its "not comparable" placeholder instead of pretending to be a real 0.
    fused = fuse_emotions(make_result(one_hot("happy")), make_result(None, available=False))

    assert fused.conflict_score == 0.0


# --- agreement with the fixed fuser ---------------------------------------


def test_adaptive_equals_fixed_when_confidences_are_equal():
    from fusion.static_fusion import fuse_emotions as fixed_fuse

    acoustic = make_result(one_hot("happy"))
    text = make_result(one_hot("sad"))

    adaptive = fuse_emotions(acoustic, text)
    fixed = fixed_fuse(acoustic, text, alpha=0.5)

    assert adaptive.acoustic_weight == pytest.approx(fixed.acoustic_weight)
    assert np.allclose(fused_vector(adaptive), fused_vector(fixed))
