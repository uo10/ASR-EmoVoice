"""Fixed-weight fusion of the acoustic and text emotion branches. Owner: A.

The fused distribution is a convex combination of the two branch distributions:

    P_f = alpha * P_a + (1 - alpha) * P_t

``alpha`` is the weight of the acoustic branch. Both the equal-weight baseline
(``alpha=0.5``) and a fixed weight searched on the validation split are supported
by passing ``alpha`` explicitly; the search itself belongs to the experiment
scripts, not to this module.

Degradation rules from ``docs/architecture.md``:

- One branch available: that branch supplies the result and the weights become
  1/0.
- Neither branch available: no distribution is fabricated. The result carries
  ``probabilities=None``, ``label="uncertain"``, ``is_uncertain=True`` and
  weights 0/0 so the dialogue layer can state the failure instead of inventing
  a reason for a reply.

``conflict_score`` stays at 0.0 here. Conflict detection is computed by
``fusion/conflict_detection.py`` and is only meaningful when both branches
produced a distribution, so a placeholder of 0.0 marks "not comparable".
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

DEFAULT_ACOUSTIC_WEIGHT = 0.5

# Placeholder used when the two branches cannot be compared.
NOT_COMPARABLE_CONFLICT = 0.0


def _usable(result: EmotionResult, name: str) -> bool:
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


def _check_alpha(alpha: float) -> float:
    """Validate the acoustic weight and return it as a plain float."""
    value = float(alpha)
    if not np.isfinite(value):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {value}")
    return value


def _fuse_single(result: EmotionResult, acoustic_weight: float) -> FusionResult:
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


def fuse_emotions(
    acoustic: EmotionResult,
    text: EmotionResult,
    alpha: float = DEFAULT_ACOUSTIC_WEIGHT,
) -> FusionResult:
    """Fuse two emotion distributions with a fixed acoustic weight.

    Args:
        acoustic: Acoustic branch result.
        text: Text branch result.
        alpha: Weight of the acoustic branch, in ``[0, 1]``.

    Returns:
        A ``FusionResult`` whose probabilities are ``None`` only when both
        branches are unavailable.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]`` or either available
            branch carries an invalid distribution.
    """
    weight = _check_alpha(alpha)
    acoustic_ok = _usable(acoustic, "acoustic")
    text_ok = _usable(text, "text")

    if acoustic_ok and text_ok:
        acoustic_probabilities = validate_distribution(
            acoustic.probabilities, "acoustic.probabilities"
        )
        text_probabilities = validate_distribution(
            text.probabilities, "text.probabilities"
        )
        fused = weight * acoustic_probabilities + (1.0 - weight) * text_probabilities
        # Guard against float drift so the convex combination still satisfies
        # the shared distribution contract.
        fused = validate_distribution(fused, "fused.probabilities")
        return FusionResult(
            probabilities=fused,
            label=argmax_label(fused),
            confidence=float(np.max(fused)),
            acoustic_weight=weight,
            text_weight=1.0 - weight,
            conflict_score=NOT_COMPARABLE_CONFLICT,
            is_uncertain=False,
        )

    if acoustic_ok:
        return _fuse_single(acoustic, acoustic_weight=1.0)

    if text_ok:
        return _fuse_single(text, acoustic_weight=0.0)

    return FusionResult(
        probabilities=None,
        label=UNCERTAIN_LABEL,
        confidence=0.0,
        acoustic_weight=0.0,
        text_weight=0.0,
        conflict_score=NOT_COMPARABLE_CONFLICT,
        is_uncertain=True,
    )
