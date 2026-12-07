import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    EMOTIONS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    AudioSample,
    EmotionResult,
    argmax_label,
    validate_distribution,
)

EXPECTED_LABELS = ("happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful")


def one_hot(index: int) -> np.ndarray:
    vector = np.zeros(NUM_CLASSES, dtype=np.float64)
    vector[index] = 1.0
    return vector


# --- label constants -------------------------------------------------------


def test_label_order_is_exact():
    assert DATASET_LABELS == EXPECTED_LABELS


def test_class_count_derives_from_labels():
    assert NUM_CLASSES == len(DATASET_LABELS) == 7


def test_emotions_is_alias_not_second_table():
    assert EMOTIONS is DATASET_LABELS


def test_uncertain_is_not_a_training_label():
    assert UNCERTAIN_LABEL not in DATASET_LABELS


# --- audio contract --------------------------------------------------------


def test_audio_default_sample_rate():
    assert AudioSample(np.zeros(160)).sample_rate == 16000


# --- unavailable state -----------------------------------------------------


def test_unavailable_modality_contract():
    # A uniform vector would be a fabricated prediction; the contract requires None.
    result = EmotionResult(None, "uncertain", 0.0, 0.0, available=False)
    assert not result.available
    assert result.probabilities is None
    assert result.label == UNCERTAIN_LABEL
    assert result.confidence == 0.0


# --- distribution validation ----------------------------------------------


def test_each_one_hot_validates_and_maps_to_its_label():
    for index, label in enumerate(EXPECTED_LABELS):
        vector = one_hot(index)
        validated = validate_distribution(vector)
        assert validated.shape == (7,)
        assert argmax_label(vector) == label


def test_newly_added_classes_are_reachable():
    # surprised / disgusted / fearful must be first-class, not folded into neutral.
    for label in ("surprised", "disgusted", "fearful"):
        index = DATASET_LABELS.index(label)
        assert argmax_label(one_hot(index)) == label


def test_uniform_distribution_is_valid():
    validate_distribution(np.full(NUM_CLASSES, 1.0 / NUM_CLASSES))


def test_ties_resolve_to_earliest_label():
    vector = np.zeros(NUM_CLASSES)
    vector[DATASET_LABELS.index("surprised")] = 0.5
    vector[DATASET_LABELS.index("fearful")] = 0.5
    assert argmax_label(vector) == "surprised"


@pytest.mark.parametrize(
    "bad_vector",
    [
        np.zeros(4),  # old four-class dimension
        np.zeros(6),
        np.zeros(8),
        np.full(7, 1.0 / 7) * 2.0,  # does not sum to one
        np.full(7, 1.0 / 7) - 0.01,  # sums below one
    ],
)
def test_invalid_shapes_and_sums_are_rejected(bad_vector):
    with pytest.raises(ValueError):
        validate_distribution(bad_vector)


def test_negative_values_are_rejected():
    vector = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)
    vector[0] = -0.1
    vector[1] += 0.1
    with pytest.raises(ValueError):
        validate_distribution(vector)


def test_non_finite_values_are_rejected():
    vector = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)
    vector[3] = np.nan
    with pytest.raises(ValueError):
        validate_distribution(vector)


def test_none_is_rejected_by_validator():
    with pytest.raises(ValueError):
        validate_distribution(None)


def test_validator_does_not_mutate_input():
    vector = one_hot(2)
    original = vector.copy()
    validate_distribution(vector)
    assert np.array_equal(vector, original)
