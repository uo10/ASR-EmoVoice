"""Entropy-weighted adaptive fusion. Owner: A.

The acoustic and text branches are weighted by how confident each one is, using
the normalised entropy of its own distribution as the confidence measure:

    H(P) = -sum_i p_i * ln(p_i)          with 0 * ln(0) defined as 0
    C(P) = 1 - H(P) / ln(K)              K = len(DATASET_LABELS) = 7
    alpha = (C(P_a) + eps) / (C(P_a) + C(P_t) + 2 * eps)
    P_f = alpha * P_a + (1 - alpha) * P_t

``C`` is 0 for the uniform distribution (every class equally likely, entropy
``ln 7``) and 1 for a one-hot distribution (entropy 0). ``eps`` keeps the weight
defined when both branches report zero confidence; with the default ``eps`` that
case degenerates to the equal-weight 0.5, which is the intended neutral
fallback.

A high confidence is not a correctness guarantee, and a high-entropy branch is
not necessarily wrong. The weight only redistributes trust between the two
modalities; it does not create evidence. Probability calibration is out of
scope for this module.

Degradation rules match ``fusion/static_fusion.py`` and come from the same
private helpers, so the two fusers cannot drift apart:

- One branch available: that branch supplies the result and the weights become
  1/0. The adaptive weight is not applied to a single branch.
- Neither branch available: ``probabilities=None``, ``label="uncertain"``,
  ``is_uncertain=True`` and weights 0/0. No distribution is fabricated.

``conflict_score`` stays at 0.0 here. Jensen-Shannon conflict detection lives in
``fusion/conflict_detection.py`` and is only meaningful when both branches
produced a distribution.
"""

from __future__ import annotations

import numpy as np

from core.schemas import (
    NUM_CLASSES,
    EmotionResult,
    FusionResult,
    validate_distribution,
)

from fusion._common import (
    NOT_COMPARABLE_CONFLICT,
    check_weight,
    combine,
    single_branch_result,
    uncertain_result,
    usable_branch,
)

__all__ = [
    "DEFAULT_EPSILON",
    "NOT_COMPARABLE_CONFLICT",
    "adaptive_alpha",
    "entropy_confidence",
    "fuse_emotions",
]

# Smoothing constant from docs/architecture.md. Keeps ``alpha`` defined when
# both branches report zero confidence.
DEFAULT_EPSILON = 1e-6

# ln(K) for the frozen seven-class contract. Computed from the constant so a
# future change to DATASET_LABELS cannot leave a stale denominator behind.
_LOG_CLASS_COUNT = float(np.log(NUM_CLASSES))


def _check_epsilon(epsilon: float) -> float:
    """Validate the smoothing constant and return it as a plain float."""
    value = float(epsilon)
    if not np.isfinite(value):
        raise ValueError(f"epsilon must be finite, got {epsilon!r}")
    if value <= 0.0:
        raise ValueError(
            f"epsilon must be positive, got {value}; with epsilon=0 the weight "
            "is undefined when both branches report zero confidence"
        )
    return value


def entropy_confidence(probabilities: np.ndarray) -> float:
    """Return the normalised entropy confidence ``C(P)`` in ``[0, 1]``.

    Args:
        probabilities: A valid distribution over ``DATASET_LABELS``.

    Returns:
        ``1 - H(P) / ln(K)``. Zero for the uniform distribution, one for a
        one-hot distribution.

    Raises:
        ValueError: If the vector does not satisfy the shared distribution
            contract.
    """
    vector = validate_distribution(probabilities, "probabilities")

    # Only positive entries contribute; ``0 * ln(0)`` is defined as 0 here
    # instead of producing a NaN.
    positive = vector[vector > 0.0]
    entropy = float(-np.sum(positive * np.log(positive)))

    # Entropy of a distribution summing to 1 within SUM_TOLERANCE can land a few
    # ulps outside [0, ln K]. Clip so the confidence stays a legal weight.
    confidence = 1.0 - entropy / _LOG_CLASS_COUNT
    return float(min(1.0, max(0.0, confidence)))


def _alpha_from_confidences(
    acoustic_confidence: float, text_confidence: float, smoothing: float
) -> float:
    """Apply the weight formula to two already-computed confidences."""
    return check_weight(
        (acoustic_confidence + smoothing)
        / (acoustic_confidence + text_confidence + 2.0 * smoothing),
        "alpha",
    )


def adaptive_alpha(
    acoustic: EmotionResult,
    text: EmotionResult,
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    """Return the acoustic weight implied by both branches' confidences.

    This is a pure function of the two distributions; it does not apply the
    degradation rules for missing branches, so callers that need a
    ``FusionResult`` should call :func:`fuse_emotions` instead.

    Args:
        acoustic: Acoustic branch result with a valid distribution.
        text: Text branch result with a valid distribution.
        epsilon: Positive smoothing constant.

    Returns:
        ``(C(P_a) + eps) / (C(P_a) + C(P_t) + 2 * eps)`` in ``[0, 1]``.

    Raises:
        ValueError: If ``epsilon`` is not positive and finite, or either branch
            is unavailable or carries an invalid distribution.
    """
    smoothing = _check_epsilon(epsilon)
    for result, name in ((acoustic, "acoustic"), (text, "text")):
        if not usable_branch(result, name):
            raise ValueError(
                f"{name} branch is unavailable; adaptive_alpha needs both "
                "distributions. Use fuse_emotions for the degradation path."
            )

    acoustic_confidence = entropy_confidence(
        validate_distribution(acoustic.probabilities, "acoustic.probabilities")
    )
    text_confidence = entropy_confidence(
        validate_distribution(text.probabilities, "text.probabilities")
    )
    return _alpha_from_confidences(acoustic_confidence, text_confidence, smoothing)


def fuse_emotions(
    acoustic: EmotionResult,
    text: EmotionResult,
    epsilon: float = DEFAULT_EPSILON,
) -> FusionResult:
    """Fuse two emotion distributions, weighting each branch by its confidence.

    Args:
        acoustic: Acoustic branch result.
        text: Text branch result.
        epsilon: Positive smoothing constant for the weight formula.

    Returns:
        A ``FusionResult`` whose probabilities are ``None`` only when both
        branches are unavailable.

    Raises:
        ValueError: If ``epsilon`` is not positive and finite, or either
            available branch carries an invalid distribution.
    """
    smoothing = _check_epsilon(epsilon)
    acoustic_ok = usable_branch(acoustic, "acoustic")
    text_ok = usable_branch(text, "text")

    if acoustic_ok and text_ok:
        acoustic_probabilities = validate_distribution(
            acoustic.probabilities, "acoustic.probabilities"
        )
        text_probabilities = validate_distribution(
            text.probabilities, "text.probabilities"
        )
        acoustic_confidence = entropy_confidence(acoustic_probabilities)
        text_confidence = entropy_confidence(text_probabilities)
        weight = _alpha_from_confidences(
            acoustic_confidence, text_confidence, smoothing
        )
        return combine(acoustic_probabilities, text_probabilities, weight)

    if acoustic_ok:
        return single_branch_result(acoustic, acoustic_weight=1.0)

    if text_ok:
        return single_branch_result(text, acoustic_weight=0.0)

    return uncertain_result()
