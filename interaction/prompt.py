"""Prompt construction and per-emotion reply strategies. Owner: A.

The predicted emotion is tentative context, never a claim about the speaker's
real mental state. Prompts therefore instruct the model to adapt tone without
diagnosing the user, and to avoid restating the emotion label back at them.

Strategies cover all seven ``DATASET_LABELS`` plus the ``uncertain`` rejection
state. ``uncertain`` uses a neutral strategy that does not assert an emotion.
"""

from __future__ import annotations

from core.schemas import DATASET_LABELS, UNCERTAIN_LABEL, FusionResult

MAX_HISTORY_TURNS = 6

# Per-emotion guidance. Keys cover DATASET_LABELS plus "uncertain"; the mapping
# is asserted against DATASET_LABELS at import time below.
EMOTION_STRATEGIES: dict[str, str] = {
    "happy": (
        "The speaker sounds positive. Acknowledge the good mood briefly and "
        "respond warmly, without exaggerating or overpromising."
    ),
    "sad": (
        "The speaker sounds low. Be gentle and patient. Do not lecture, do not "
        "assume the cause, and do not claim to know how they feel."
    ),
    "angry": (
        "The speaker sounds agitated. Stay calm and concise. Address the "
        "practical problem first; do not mirror the anger or argue back."
    ),
    "neutral": (
        "The speaker sounds neutral. Answer normally and prioritise information "
        "and efficiency over emotional framing."
    ),
    "surprised": (
        "The speaker sounds surprised. Acknowledge the unexpected element and "
        "add a short clarification where it helps."
    ),
    "disgusted": (
        "The speaker expresses distaste or discomfort. Respect the reaction "
        "without amplifying hostility or agreeing with any judgement of others."
    ),
    "fearful": (
        "The speaker sounds uneasy. Reply steadily and offer concrete help. Do "
        "not assume real danger or give alarming advice."
    ),
    UNCERTAIN_LABEL: (
        "The emotion is uncertain or unavailable. Do not guess the speaker's "
        "mood. Use a neutral, helpful tone and ask for clarification if needed."
    ),
}

SYSTEM_INSTRUCTIONS = (
    "You are a Mandarin voice assistant. Reply in Chinese, in one to three "
    "short spoken sentences suitable for text-to-speech. Use the transcript as "
    "the user's actual words. Treat the emotion signal as a hint about tone "
    "only: never diagnose the user's mental state, never state the emotion "
    "label explicitly, and never invent facts the user did not say. When the "
    "tone hint and what the user actually said disagree, follow what the user "
    "said."
)


def _validate_strategy_table() -> None:
    expected = set(DATASET_LABELS) | {UNCERTAIN_LABEL}
    if set(EMOTION_STRATEGIES) != expected:
        missing = expected - set(EMOTION_STRATEGIES)
        extra = set(EMOTION_STRATEGIES) - expected
        raise RuntimeError(
            f"EMOTION_STRATEGIES mismatch. missing={sorted(missing)} "
            f"extra={sorted(extra)}"
        )


_validate_strategy_table()


def strategy_for(label: str) -> str:
    """Return the tone guidance for ``label``.

    Unknown labels fall back to the uncertain strategy rather than raising, so a
    malformed upstream result degrades to a neutral reply.
    """
    return EMOTION_STRATEGIES.get(label, EMOTION_STRATEGIES[UNCERTAIN_LABEL])


def format_history(history: list | None, max_turns: int = MAX_HISTORY_TURNS) -> str:
    """Render recent dialogue turns as plain text.

    Accepts a list of mappings with ``role`` and ``content`` keys, or
    ``(role, content)`` tuples. Only the last ``max_turns`` entries are kept so
    prompts stay bounded.
    """
    if not history:
        return ""

    lines: list[str] = []
    for turn in history[-max_turns:]:
        if isinstance(turn, dict):
            role = str(turn.get("role", "user"))
            content = str(turn.get("content", ""))
        else:
            try:
                role, content = turn
            except (TypeError, ValueError):
                continue
            role, content = str(role), str(content)
        content = content.strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_prompt(
    text: str, emotion: FusionResult, history: list | None = None
) -> str:
    """Build the prompt for the LLM.

    Args:
        text: ASR transcript, treated as the user's actual words.
        emotion: Fused result supplying the tentative tone hint.
        history: Optional earlier turns.

    Returns:
        A single prompt string. The emotion label itself is passed only as a
        tone hint inside the strategy text, not as a claim about the user.

    Raises:
        ValueError: If ``text`` is empty or only whitespace.
    """
    transcript = (text or "").strip()
    if not transcript:
        raise ValueError("text must be a non-empty transcript")

    label = getattr(emotion, "label", UNCERTAIN_LABEL)
    confidence = float(getattr(emotion, "confidence", 0.0) or 0.0)
    is_uncertain = bool(getattr(emotion, "is_uncertain", False))
    if is_uncertain:
        label = UNCERTAIN_LABEL

    sections = [SYSTEM_INSTRUCTIONS, "", f"Tone guidance: {strategy_for(label)}"]

    if not is_uncertain:
        sections.append(
            f"Emotion signal: {label} (confidence {confidence:.2f}, tentative)."
        )

    history_text = format_history(history)
    if history_text:
        sections += ["", "Earlier turns:", history_text]

    sections += ["", f"User transcript: {transcript}", "", "Reply:"]
    return "\n".join(sections)
