"""Dialogue orchestration with rule-based fallback. Owner: A.

``generate_reply`` prefers the configured LLM and falls back to a deterministic
rule template when the LLM is unavailable, so the system always returns a usable
reply. The fallback never fabricates a transcript: if the transcript is missing,
the caller is told to re-record instead of guessing what the user said.

Predicted emotion is tentative tone context only. Templates describe the
response strategy, not the speaker's mental state, and the emotion label is not
echoed back to the user.
"""

from __future__ import annotations

from core.schemas import DATASET_LABELS, UNCERTAIN_LABEL, FusionResult

from interaction import llm_client
from interaction.prompt import build_prompt

EMPTY_TRANSCRIPT_REPLY = "我没有听清，请再说一遍。"

# Deterministic fallback templates keyed by label. Keys cover DATASET_LABELS plus
# "uncertain"; validated against DATASET_LABELS at import time.
FALLBACK_TEMPLATES: dict[str, str] = {
    "happy": "听起来你心情不错。{text}——需要我再多说一些吗？",
    "sad": "我在听。{text}如果你愿意，可以慢慢说，我们再一起看看怎么办。",
    "angry": "明白你的顾虑。关于「{text}」，我先说明关键信息，再看怎么处理。",
    "neutral": "收到。关于「{text}」，我按步骤说明一下。",
    "surprised": "这确实有些出乎意料。关于「{text}」，我补充一点说明。",
    "disgusted": "理解你的感受。关于「{text}」，我尽量客观地说明情况。",
    "fearful": "我在。关于「{text}」，我们一步一步来，先确认最要紧的部分。",
    UNCERTAIN_LABEL: "收到你的问题：{text}。我先按常规方式回答，如有偏差请纠正我。",
}


def _validate_template_table() -> None:
    expected = set(DATASET_LABELS) | {UNCERTAIN_LABEL}
    if set(FALLBACK_TEMPLATES) != expected:
        missing = expected - set(FALLBACK_TEMPLATES)
        extra = set(FALLBACK_TEMPLATES) - expected
        raise RuntimeError(
            f"FALLBACK_TEMPLATES mismatch. missing={sorted(missing)} "
            f"extra={sorted(extra)}"
        )


_validate_template_table()


def fallback_reply(text: str, emotion: FusionResult | None) -> str:
    """Return a deterministic reply that never depends on an external service."""
    transcript = (text or "").strip()
    if not transcript:
        return EMPTY_TRANSCRIPT_REPLY

    label = getattr(emotion, "label", UNCERTAIN_LABEL) if emotion else UNCERTAIN_LABEL
    if emotion is None or getattr(emotion, "is_uncertain", False):
        label = UNCERTAIN_LABEL

    template = FALLBACK_TEMPLATES.get(label, FALLBACK_TEMPLATES[UNCERTAIN_LABEL])
    return template.format(text=transcript)


def generate_reply(
    text: str, emotion: FusionResult, history: list | None = None
) -> str:
    """Generate an emotion-aware reply, degrading to rules when the LLM fails.

    Args:
        text: ASR transcript. Empty text is not passed to the LLM; the caller
            receives a request to re-record.
        emotion: Fused emotion result used as tentative tone context.
        history: Optional earlier turns.

    Returns:
        A non-empty reply string. Never raises for a recoverable LLM failure.
    """
    transcript = (text or "").strip()
    if not transcript:
        return EMPTY_TRANSCRIPT_REPLY

    try:
        prompt = build_prompt(transcript, emotion, history)
    except ValueError:
        return EMPTY_TRANSCRIPT_REPLY

    try:
        reply = llm_client.generate(prompt)
    except llm_client.LLMUnavailableError:
        return fallback_reply(transcript, emotion)
    except Exception:
        # Any unexpected failure still yields a usable reply rather than a
        # traceback in the UI.
        return fallback_reply(transcript, emotion)

    reply = (reply or "").strip()
    if not reply:
        return fallback_reply(transcript, emotion)
    return reply
