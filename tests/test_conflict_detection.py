"""Tests for Jensen-Shannon conflict detection and rejection. Owner: A.

Covers the A2-02 acceptance criteria that do not need validation data: identical
distributions score 0, the score is symmetric, mutually exclusive one-hots reach
``ln 2``, the range stays ``[0, ln 2]`` for seven classes, and a missing
modality degrades instead of producing a bogus score. Threshold selection is
data-dependent and deliberately untested here; only the application of a given
threshold is.
"""

import math

import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    FusionResult,
    validate_distribution,
)
from fusion.conflict_detection import (
    JS_MAX,
    conflict_score,
    js_divergence,
    mark_uncertain,
    should_reject,
)

NEW_LABELS = ("surprised", "disgusted", "fearful")


def one_hot(label: str) -> np.ndarray:
    vector = np.zeros(NUM_CLASSES, dtype=np.float64)
    vector[DATASET_LABELS.index(label)] = 1.0
    return vector


def uniform() -> np.ndarray:
    return np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)


def make_fusion(
    probabilities=None,
    *,
    label: str = "happy",
    confidence: float = 0.5,
    conflict: float = 0.0,
    acoustic_weight: float = 0.5,
    is_uncertain: bool = False,
) -> FusionResult:
    return FusionResult(
        probabilities=probabilities,
        label=label,
        confidence=confidence,
        acoustic_weight=acoustic_weight,
        text_weight=1.0 - acoustic_weight,
        conflict_score=conflict,
        is_uncertain=is_uncertain,
    )


# --- the ln 2 bound -------------------------------------------------------


def test_js_max_is_natural_log_of_two():
    assert JS_MAX == pytest.approx(math.log(2.0))
    assert JS_MAX == pytest.approx(0.6931471805599453)


def test_js_max_does_not_depend_on_class_count():
    # ln 2 is a property of the two-component mixture, not of the label table,
    # so the seven-class contract must not widen it.
    assert JS_MAX == pytest.approx(math.log(2.0))
    assert JS_MAX < math.log(NUM_CLASSES)


# --- identical and disjoint distributions --------------------------------


@pytest.mark.parametrize("label", DATASET_LABELS)
def test_identical_one_hot_scores_zero(label):
    vector = one_hot(label)

    assert js_divergence(vector, vector) == pytest.approx(0.0, abs=1e-12)


def test_identical_uniform_scores_zero():
    assert js_divergence(uniform(), uniform()) == pytest.approx(0.0, abs=1e-12)


def test_identical_arbitrary_distribution_scores_zero():
    distribution = np.array([0.1, 0.2, 0.05, 0.3, 0.1, 0.15, 0.1])
    validate_distribution(distribution)

    assert js_divergence(distribution, distribution) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("left,right", [
    ("happy", "sad"),
    ("angry", "neutral"),
    ("surprised", "fearful"),
    ("disgusted", "happy"),
])
def test_disjoint_one_hots_reach_ln_two(left, right):
    assert js_divergence(one_hot(left), one_hot(right)) == pytest.approx(JS_MAX)


def test_newly_added_labels_reach_ln_two():
    # The three classes added in the seven-class migration behave like any other.
    for label in NEW_LABELS:
        other = "happy" if label != "happy" else "sad"
        assert js_divergence(one_hot(label), one_hot(other)) == pytest.approx(JS_MAX)


# --- symmetry and range ---------------------------------------------------


def test_divergence_is_symmetric():
    acoustic = np.array([0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0])
    text = one_hot("angry")

    assert js_divergence(acoustic, text) == pytest.approx(js_divergence(text, acoustic))


@pytest.mark.parametrize("label", DATASET_LABELS)
def test_divergence_from_uniform_is_within_range(label):
    score = js_divergence(uniform(), one_hot(label))

    assert 0.0 <= score <= JS_MAX


def test_partial_overlap_is_between_zero_and_ln_two():
    acoustic = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    text = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])

    score = js_divergence(acoustic, text)

    assert 0.0 < score < JS_MAX


def test_opposite_pair_scores_higher_than_overlapping_pair():
    a = one_hot("happy")
    b = one_hot("sad")
    c = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert js_divergence(a, b) > js_divergence(a, c)


def test_no_nan_when_classes_have_zero_mass():
    # Several classes are zero in both inputs; 0 * ln(0) must be defined as 0.
    acoustic = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    text = np.array([0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0])

    score = js_divergence(acoustic, text)

    assert math.isfinite(score)
    assert score == pytest.approx(JS_MAX)


def test_extreme_distributions_stay_finite():
    near_one = np.zeros(NUM_CLASSES)
    near_one[0] = 1.0 - 1e-12
    near_one[1] = 1e-12

    score = js_divergence(near_one, uniform())

    assert math.isfinite(score)
    assert 0.0 <= score <= JS_MAX


# --- input validation -----------------------------------------------------


@pytest.mark.parametrize(
    "bad_vector",
    [
        np.full(4, 0.25),          # previous four-class contract
        np.full(NUM_CLASSES, 0.2),  # sums to 1.4
        np.full(NUM_CLASSES, -1.0),  # negative
    ],
)
def test_invalid_distributions_are_rejected(bad_vector):
    with pytest.raises(ValueError):
        js_divergence(bad_vector, uniform())
    with pytest.raises(ValueError):
        js_divergence(uniform(), bad_vector)


def test_inputs_are_not_mutated():
    acoustic = one_hot("happy")
    text = uniform()
    acoustic_copy = acoustic.copy()
    text_copy = text.copy()

    js_divergence(acoustic, text)

    assert np.array_equal(acoustic, acoustic_copy)
    assert np.array_equal(text, text_copy)


# --- the contract alias ---------------------------------------------------


def test_conflict_score_matches_js_divergence():
    acoustic = np.array([0.5, 0.25, 0.125, 0.125, 0.0, 0.0, 0.0])
    text = one_hot("angry")

    assert conflict_score(acoustic, text) == pytest.approx(js_divergence(acoustic, text))


# --- rejection ------------------------------------------------------------


def test_no_thresholds_never_rejects():
    result = make_fusion(one_hot("happy"), confidence=0.2, conflict=JS_MAX)

    assert should_reject(result) is False


def test_low_confidence_triggers_rejection():
    result = make_fusion(one_hot("happy"), confidence=0.3)

    assert should_reject(result, confidence_threshold=0.5) is True


def test_high_confidence_passes_the_confidence_check():
    result = make_fusion(one_hot("happy"), confidence=0.9)

    assert should_reject(result, confidence_threshold=0.5) is False


def test_high_conflict_triggers_rejection():
    result = make_fusion(one_hot("happy"), confidence=0.9, conflict=JS_MAX)

    assert should_reject(result, conflict_threshold=0.3) is True


def test_low_conflict_passes_the_conflict_check():
    result = make_fusion(one_hot("happy"), confidence=0.9, conflict=0.1)

    assert should_reject(result, conflict_threshold=0.3) is False


def test_either_condition_is_sufficient():
    low_confidence = make_fusion(one_hot("happy"), confidence=0.1, conflict=0.0)
    high_conflict = make_fusion(one_hot("happy"), confidence=0.9, conflict=JS_MAX)

    for result in (low_confidence, high_conflict):
        assert should_reject(
            result, confidence_threshold=0.5, conflict_threshold=0.3
        ) is True


def test_already_uncertain_result_is_rejected():
    result = make_fusion(None, label=UNCERTAIN_LABEL, confidence=0.0, is_uncertain=True)

    assert should_reject(result) is True


def test_single_branch_result_is_not_rejected_by_the_conflict_check():
    # A single-branch fusion leaves the conflict placeholder at 0.0, which can
    # never exceed a non-negative threshold, so the conflict check stays inert.
    result = make_fusion(
        one_hot("happy"), confidence=0.9, conflict=0.0, acoustic_weight=1.0
    )

    assert should_reject(result, conflict_threshold=0.3) is False


@pytest.mark.parametrize("threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_confidence_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        should_reject(make_fusion(one_hot("happy")), confidence_threshold=threshold)


@pytest.mark.parametrize(
    "threshold", [-0.01, JS_MAX + 0.01, float("nan"), float("inf")]
)
def test_invalid_conflict_threshold_is_rejected(threshold):
    with pytest.raises(ValueError):
        should_reject(make_fusion(one_hot("happy")), conflict_threshold=threshold)


def test_threshold_at_the_boundary_is_accepted():
    assert should_reject(
        make_fusion(one_hot("happy"), confidence=0.0), confidence_threshold=0.0
    ) is False
    assert should_reject(
        make_fusion(one_hot("happy"), conflict=0.0), conflict_threshold=0.0
    ) is False


# --- mark_uncertain -------------------------------------------------------


def test_mark_uncertain_sets_the_flag_and_keeps_the_distribution():
    vector = one_hot("happy")
    result = make_fusion(vector, label="happy", confidence=0.9)

    marked = mark_uncertain(result)

    assert marked.is_uncertain is True
    # The distribution and label are retained so coverage and selective accuracy
    # can still be computed downstream.
    assert marked.probabilities is not None
    assert np.array_equal(marked.probabilities, vector)
    assert marked.label == "happy"
    assert marked.confidence == result.confidence


def test_mark_uncertain_is_idempotent():
    marked = mark_uncertain(make_fusion(one_hot("happy")))

    assert mark_uncertain(marked) is marked


def test_mark_uncertain_preserves_weights_and_conflict():
    result = make_fusion(
        one_hot("happy"), conflict=0.4, acoustic_weight=0.3
    )

    marked = mark_uncertain(result)

    assert marked.acoustic_weight == result.acoustic_weight
    assert marked.text_weight == result.text_weight
    assert marked.conflict_score == result.conflict_score
