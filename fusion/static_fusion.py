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

from core.schemas import EmotionResult, FusionResult, validate_distribution

from fusion._common import (
    NOT_COMPARABLE_CONFLICT,
    check_weight,
    combine,
    single_branch_result,
    uncertain_result,
    usable_branch,
)

__all__ = ["DEFAULT_ACOUSTIC_WEIGHT", "NOT_COMPARABLE_CONFLICT", "fuse_emotions"]

DEFAULT_ACOUSTIC_WEIGHT = 0.5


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
    weight = check_weight(alpha, "alpha")
    acoustic_ok = usable_branch(acoustic, "acoustic")
    text_ok = usable_branch(text, "text")

    if acoustic_ok and text_ok:
        return combine(
            validate_distribution(acoustic.probabilities, "acoustic.probabilities"),
            validate_distribution(text.probabilities, "text.probabilities"),
            weight,
        )

    if acoustic_ok:
        return single_branch_result(acoustic, acoustic_weight=1.0)

    if text_ok:
        return single_branch_result(text, acoustic_weight=0.0)

    return uncertain_result()
