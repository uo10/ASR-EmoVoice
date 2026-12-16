"""Jensen-Shannon conflict detection between the two emotion branches. Owner: A.

The two branches describe the same utterance, so how far apart their
distributions are is a direct signal that one of them is unreliable. The
Jensen-Shannon divergence measures that distance:

    M     = (P_a + P_t) / 2
    D_JS  = 0.5 * D_KL(P_a || M) + 0.5 * D_KL(P_t || M)

Properties that the tests pin down:

- ``D_JS >= 0``, and it is 0 exactly when the two distributions are identical.
- Symmetric in its two arguments.
- Uses the natural logarithm, so the range is ``[0, ln 2]`` regardless of the
  number of classes. Two mutually exclusive one-hot distributions reach
  ``ln 2``; seven classes do not widen the range, because ``M`` is still a
  two-point mixture.
- ``0 * ln(0)`` is defined as 0, so classes neither branch assigns mass to do
  not produce NaN.

Scope note. ``docs/architecture.md`` also lists quality/reliability weighting
(``R_m = q_m * r_m * C(P_m)``) under the same P1 item. That is deliberately not
implemented here: ``r_m`` is a validation-set reliability estimate, and the
quality term is only meaningful once a backend reports a real ``quality``
rather than the default 1.0. Implementing it without data to fit would ship a
formula that silently degrades to the entropy weighting. The hook belongs in
``adaptive_fusion`` once those numbers exist; this module stays the pure
distance measure.

Thresholds. Whether a given score is "conflicting enough to reject" depends on
the validation distribution of scores, so no default threshold is baked in here.
``should_reject`` takes the thresholds as arguments and treats ``None`` as
"rejection disabled", which keeps the core comparison report free of rejection
as the contract requires.
"""

from __future__ import annotations

import math

import numpy as np

from core.schemas import EmotionResult, FusionResult, validate_distribution

__all__ = [
    "JS_MAX",
    "conflict_score",
    "js_divergence",
    "should_reject",
]

# Upper bound of the Jensen-Shannon divergence with the natural logarithm. It
# does not grow with the class count: the mixture M has two components, so the
# bound is ln 2 even for seven classes.
JS_MAX = float(math.log(2.0))

# Absolute slack for the upper clamp. A distribution is accepted when it sums to
# one within 1e-6, so the computed divergence can exceed ln 2 by a comparable
# amount; clamping keeps the documented range honest without hiding a real
# violation, which ``validate_distribution`` already rejects.
_CLAMP_SLACK = 1e-9


def _kl(component: np.ndarray, mixture: np.ndarray) -> float:
    """Return ``D_KL(component || mixture)`` with ``0 * ln(0)`` defined as 0."""
    # ``mixture`` is the average of two nonnegative vectors, so it is strictly
    # positive wherever ``component`` is positive; no division by zero.
    positive = component > 0.0
    return float(np.sum(component[positive] * np.log(component[positive] / mixture[positive])))


def js_divergence(acoustic: np.ndarray, text: np.ndarray) -> float:
    """Return the Jensen-Shannon divergence between two distributions.

    Args:
        acoustic: Acoustic branch distribution over ``DATASET_LABELS``.
        text: Text branch distribution over ``DATASET_LABELS``.

    Returns:
        A value in ``[0, ln 2]``. Zero when the two distributions are equal,
        ``ln 2`` when their supports are disjoint.

    Raises:
        ValueError: If either argument is not a valid distribution.
    """
    acoustic_vector = validate_distribution(acoustic, "acoustic")
    text_vector = validate_distribution(text, "text")

    mixture = 0.5 * (acoustic_vector + text_vector)
    divergence = 0.5 * _kl(acoustic_vector, mixture) + 0.5 * _kl(text_vector, mixture)

    # Clamp into the theoretical range. Floating-point error, or a pair of
    # vectors that each sum to one only within the 1e-6 tolerance, can push the
    # raw value marginally outside it.
    return float(min(JS_MAX, max(0.0, divergence)))


def conflict_score(acoustic: np.ndarray, text: np.ndarray) -> float:
    """Return the disagreement between the two branches as a JS divergence.

    This is the name used by the shared contract in ``docs/architecture.md``;
    it is an alias for :func:`js_divergence` kept so callers do not depend on
    which divergence the implementation happens to use.
    """
    return js_divergence(acoustic, text)


def should_reject(
    result: FusionResult,
    *,
    confidence_threshold: float | None = None,
    conflict_threshold: float | None = None,
) -> bool:
    """Return True when a fused result is too weak to act on confidently.

    Two independent reasons can trigger rejection:

    - ``confidence_threshold``: the fused maximum probability is below it, so no
      single label is clear enough.
    - ``conflict_threshold``: the branches disagree more than it, so the
      agreement behind the fused label is suspect.

    A ``None`` threshold disables that check, so the default behaviour is "never
    reject" and the core comparison stays free of rejection. Thresholds must be
    chosen on the validation split; this function only applies them.

    A result that is already uncertain (both branches failed) returns True: it
    is not actionable regardless of thresholds. A single-branch result has no
    comparable conflict score, so only the confidence check applies to it.

    Args:
        result: The fused result to judge.
        confidence_threshold: Minimum acceptable fused confidence, or ``None``.
        conflict_threshold: Maximum acceptable conflict score, or ``None``.

    Returns:
        True when the result should be treated as uncertain.

    Raises:
        ValueError: If a provided threshold is non-finite or outside its range.
    """
    if confidence_threshold is not None:
        confidence = float(confidence_threshold)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got {confidence_threshold!r}"
            )
    if conflict_threshold is not None:
        conflict = float(conflict_threshold)
        if not math.isfinite(conflict) or not 0.0 <= conflict <= JS_MAX:
            raise ValueError(
                f"conflict_threshold must be in [0, ln 2], got {conflict_threshold!r}"
            )

    if result.is_uncertain or result.probabilities is None:
        return True

    if confidence_threshold is not None and result.confidence < confidence_threshold:
        return True

    # A single-branch fusion leaves ``conflict_score`` at its 0.0 placeholder
    # ("not comparable"). Since every legal threshold is >= 0, the placeholder
    # can never exceed it, so the conflict check is simply inert for those
    # results and needs no separate branch here.
    if conflict_threshold is not None and result.conflict_score > conflict_threshold:
        return True

    return False


def mark_uncertain(result: FusionResult) -> FusionResult:
    """Return ``result`` with the uncertain flag set, keeping its distribution.

    The distribution and label are retained on purpose: selective-prediction
    evaluation needs to know both the rejection decision and what would have
    been predicted, and ``interaction/prompt.py`` already overrides the label
    with ``uncertain`` when ``is_uncertain`` is set. Dropping the probabilities
    would make coverage and selective accuracy impossible to compute.
    """
    if result.is_uncertain:
        return result
    return FusionResult(
        probabilities=result.probabilities,
        label=result.label,
        confidence=result.confidence,
        acoustic_weight=result.acoustic_weight,
        text_weight=result.text_weight,
        conflict_score=result.conflict_score,
        is_uncertain=True,
    )
