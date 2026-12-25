"""Internal helpers shared by the fusion modules. Owner: A.

This module is deliberately private: it is not part of the public contract in
``docs/architecture.md`` and must not be imported outside ``fusion/``. Both
``static_fusion`` and ``adaptive_fusion`` use it so the degradation rules are
written once. Two copies of "one branch failed / both branches failed" is
exactly the kind of drift the shared contract forbids.
"""

from __future__ import annotations

import numpy as np

from core.schemas import (
    UNCERTAIN_LABEL,
    EmotionResult,
    FusionResult,
    argmax_label,
    validate_distribution,
)

# Placeholder used when the two branches cannot be compared. Conflict detection
# lives in ``fusion/conflict_detection.py`` and is only meaningful when both
# branches produced a distribution, so 0.0 marks "not comparable".
NOT_COMPARABLE_CONFLICT = 0.0


def usable_branch(result: EmotionResult, name: str) -> bool:
    """Return True when a branch produced a distribution that can be fused.

    The shared contract defines the unavailable state as ``available=False``
    with ``probabilities=None``. An ``available=True`` result without
    probabilities is therefore inconsistent and raises instead of being
    silently treated as a failed branch.
    """
    if not result.available:
        return False
    if result.probabilities is None:
        raise ValueError(
            f"{name}.available is True but probabilities is None; "
            "an unavailable branch must set available=False"
        )
    return True


def check_weight(weight: float, name: str = "weight") -> float:
    """Validate a weight in ``[0, 1]`` and return it as a plain float."""
    value = float(weight)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {weight!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value}")
    return value


def single_branch_result(result: EmotionResult, acoustic_weight: float) -> FusionResult:
    """Build a result from a single available branch."""
    probabilities = validate_distribution(result.probabilities, "probabilities")
    return FusionResult(
        probabilities=probabilities,
        label=argmax_label(probabilities),
        confidence=float(np.max(probabilities)),
        acoustic_weight=acoustic_weight,
        text_weight=1.0 - acoustic_weight,
        conflict_score=NOT_COMPARABLE_CONFLICT,
        is_uncertain=False,
    )


def uncertain_result() -> FusionResult:
    """Build the both-branches-failed result.

    No distribution is fabricated: ``probabilities`` stays ``None`` so the
    dialogue layer states the failure instead of inventing a reason for a reply.
    """
    return FusionResult(
        probabilities=None,
        label=UNCERTAIN_LABEL,
        confidence=0.0,
        acoustic_weight=0.0,
        text_weight=0.0,
        conflict_score=NOT_COMPARABLE_CONFLICT,
        is_uncertain=True,
    )


def combine(
    acoustic_probabilities: np.ndarray,
    text_probabilities: np.ndarray,
    acoustic_weight: float,
) -> FusionResult:
    """Return the convex combination of two validated distributions.

    ``conflict_score`` is the Jensen-Shannon divergence between the two branch
    distributions. It is computed here rather than left as a placeholder because
    both branches contributed, which is exactly the condition under which the
    score is meaningful. Importing inside the function avoids a module cycle:
    ``conflict_detection`` imports ``core.schemas`` only, but keeping the edge
    one-directional at module level makes the dependency order obvious.
    """
    from fusion.conflict_detection import conflict_score

    fused = (
        acoustic_weight * acoustic_probabilities
        + (1.0 - acoustic_weight) * text_probabilities
    )
    # Guard against float drift so the convex combination still satisfies the
    # shared distribution contract. Both inputs are valid distributions, so
    # the convex combination sums to one up to the inputs' own tolerance and
    # floating-point error; dividing by the sum removes that drift instead of
    # rejecting an otherwise valid pair whose inputs sit near the 1e-6
    # tolerance boundary.
    fused = validate_distribution(fused / fused.sum(), "fused.probabilities")
    return FusionResult(
        probabilities=fused,
        label=argmax_label(fused),
        confidence=float(np.max(fused)),
        acoustic_weight=acoustic_weight,
        text_weight=1.0 - acoustic_weight,
        conflict_score=conflict_score(acoustic_probabilities, text_probabilities),
        is_uncertain=False,
    )
