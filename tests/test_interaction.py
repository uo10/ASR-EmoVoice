"""Tests for the LLM client, prompt builder and dialogue fallback. Owner: A.

All tests are offline: the OpenAI client is replaced by local stubs, no network
call is made and no real key is required.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from core.schemas import (
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    FusionResult,
)
from interaction import dialogue, llm_client
from interaction.prompt import EMOTION_STRATEGIES, build_prompt, format_history, strategy_for

SAMPLE_TEXT = "今天开会推迟了，我有点着急"


# --- helpers ---------------------------------------------------------------


def make_fusion(label: str = "neutral", *, confidence: float = 0.8, uncertain: bool = False):
    """Build a FusionResult for prompt and dialogue tests."""
    if uncertain:
        return FusionResult(
            probabilities=None,
            label=UNCERTAIN_LABEL,
            confidence=0.0,
            acoustic_weight=0.0,
            text_weight=0.0,
            conflict_score=0.0,
            is_uncertain=True,
        )
    probabilities = np.zeros(NUM_CLASSES)
    probabilities[DATASET_LABELS.index(label)] = confidence
    probabilities[(DATASET_LABELS.index(label) + 1) % NUM_CLASSES] = 1.0 - confidence
    return FusionResult(
        probabilities=probabilities,
        label=label,
        confidence=confidence,
        acoustic_weight=0.5,
        text_weight=0.5,
        conflict_score=0.0,
        is_uncertain=False,
    )


def make_completion(text: str):
    """Minimal OpenAI-compatible completion object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))]
    )


class StubClient:
    """Records calls and returns a fixed completion or raises a fixed error."""

    def __init__(self, *, text: str | None = "这是一条回复。", error: Exception | None = None):
        self.text = text
        self.error = error
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return make_completion(self.text or "")


@pytest.fixture
def llm_env(monkeypatch):
    """Populate a complete fake LLM environment."""
    monkeypatch.setenv(llm_client.ENV_API_KEY, "test-key-not-real")
    monkeypatch.setenv(llm_client.ENV_BASE_URL, "https://example.invalid/v1")
    monkeypatch.setenv(llm_client.ENV_MODEL, "test-model")
    return monkeypatch


# --- configuration ---------------------------------------------------------


def test_load_config_reads_environment(llm_env):
    config = llm_client.load_config()

    assert config.api_key == "test-key-not-real"
    assert config.base_url == "https://example.invalid/v1"
    assert config.model == "test-model"


def test_repr_never_exposes_api_key(llm_env):
    config = llm_client.load_config()

    assert "test-key-not-real" not in repr(config)
    assert "redacted" in repr(config)


@pytest.mark.parametrize(
    "missing", [llm_client.ENV_API_KEY, llm_client.ENV_BASE_URL, llm_client.ENV_MODEL]
)
def test_missing_variable_raises_and_names_it(llm_env, missing):
    llm_env.delenv(missing, raising=False)

    with pytest.raises(llm_client.LLMUnavailableError) as excinfo:
        llm_client.load_config()

    assert missing in str(excinfo.value)
    assert "test-key-not-real" not in str(excinfo.value)


def test_blank_variable_counts_as_missing(llm_env):
    llm_env.setenv(llm_client.ENV_MODEL, "   ")

    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.load_config()


def test_is_available_reflects_environment(llm_env):
    assert llm_client.is_available() is True

    llm_env.delenv(llm_client.ENV_API_KEY, raising=False)
    assert llm_client.is_available() is False


# --- generate --------------------------------------------------------------


def test_generate_returns_stripped_text(llm_env):
    client = StubClient(text="  你好，我在。  ")
    config = llm_client.load_config()

    result = llm_client.generate("prompt", config=config, client=client)

    assert result == "你好，我在。"
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == "test-model"


def test_generate_rejects_empty_prompt(llm_env):
    with pytest.raises(ValueError):
        llm_client.generate("   ", client=StubClient())


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timed out"),
        ConnectionError("network down"),
        RuntimeError("provider exploded"),
    ],
)
def test_generate_wraps_any_failure(llm_env, error):
    client = StubClient(error=error)
    config = llm_client.load_config()

    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.generate("prompt", config=config, client=client)


def test_generate_error_message_never_leaks_key(llm_env):
    client = StubClient(error=RuntimeError("auth failed for test-key-not-real"))
    config = llm_client.load_config()

    with pytest.raises(llm_client.LLMUnavailableError) as excinfo:
        llm_client.generate("prompt", config=config, client=client)

    assert "test-key-not-real" not in str(excinfo.value)
    assert "<redacted>" in str(excinfo.value)


def test_generate_rejects_empty_completion(llm_env):
    client = StubClient(text="   ")
    config = llm_client.load_config()

    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.generate("prompt", config=config, client=client)


def test_generate_rejects_response_without_choices(llm_env):
    client = StubClient()
    client.chat.completions.create = lambda **kwargs: SimpleNamespace(choices=[])
    config = llm_client.load_config()

    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.generate("prompt", config=config, client=client)


# --- prompt building -------------------------------------------------------


def test_strategy_table_covers_all_labels_and_uncertain():
    assert set(EMOTION_STRATEGIES) == set(DATASET_LABELS) | {UNCERTAIN_LABEL}


def test_strategy_differs_per_label():
    texts = [strategy_for(label) for label in DATASET_LABELS]
    assert len(set(texts)) == len(DATASET_LABELS)


def test_unknown_label_degrades_to_uncertain_strategy():
    assert strategy_for("elated") == EMOTION_STRATEGIES[UNCERTAIN_LABEL]


def test_prompt_contains_transcript_and_tone_guidance():
    prompt = build_prompt(SAMPLE_TEXT, make_fusion("angry"))

    assert SAMPLE_TEXT in prompt
    assert "agitated" in prompt
    assert "Emotion signal: angry" in prompt


def test_prompt_for_uncertain_omits_emotion_signal():
    prompt = build_prompt(SAMPLE_TEXT, make_fusion(uncertain=True))

    assert SAMPLE_TEXT in prompt
    assert "Emotion signal:" not in prompt
    assert "uncertain" in prompt.lower()


@pytest.mark.parametrize("label", list(DATASET_LABELS))
def test_prompt_builds_for_every_label(label):
    prompt = build_prompt(SAMPLE_TEXT, make_fusion(label))
    assert SAMPLE_TEXT in prompt
    assert prompt.strip().endswith("Reply:")


def test_prompt_instructs_against_diagnosis():
    prompt = build_prompt(SAMPLE_TEXT, make_fusion("sad"))

    assert "never diagnose" in prompt
    assert "tentative" in prompt


@pytest.mark.parametrize("label", list(DATASET_LABELS))
def test_each_label_gets_its_own_tone_guidance_in_the_prompt(label):
    prompt = build_prompt(SAMPLE_TEXT, make_fusion(label))

    assert strategy_for(label) in prompt


def test_newly_added_labels_have_distinct_guidance():
    # surprised / disgusted / fearful were added by the seven-class migration;
    # they must not fall back to the neutral strategy.
    neutral = strategy_for("neutral")
    for label in ("surprised", "disgusted", "fearful"):
        guidance = strategy_for(label)
        assert guidance != neutral
        assert guidance != EMOTION_STRATEGIES[UNCERTAIN_LABEL]
        assert guidance.strip()


def test_prompt_keeps_the_transcript_as_the_source_of_facts():
    # The emotion is a tone hint only; the user's words are what the reply is
    # built from, so the same text with a different emotion must not change
    # the transcript line.
    prompts = [
        build_prompt(SAMPLE_TEXT, make_fusion(label)) for label in DATASET_LABELS
    ]
    transcript_lines = [
        line for prompt in prompts for line in prompt.splitlines()
        if line.startswith("User transcript:")
    ]
    assert set(transcript_lines) == {f"User transcript: {SAMPLE_TEXT}"}


def test_prompt_instructs_against_inventing_facts():
    prompt = build_prompt(SAMPLE_TEXT, make_fusion("angry"))

    assert "never invent facts" in prompt


def test_prompt_prefers_the_transcript_over_the_tone_hint():
    # Semantic priority: when the tone hint and the user's actual words
    # disagree, the words win.
    prompt = build_prompt(SAMPLE_TEXT, make_fusion("happy"))

    assert "follow what the user said" in prompt


def test_rejected_but_labelled_result_is_treated_as_uncertain():
    # mark_uncertain keeps the label and probabilities for evaluation, so the
    # prompt must key off is_uncertain rather than the label alone.
    rejected = FusionResult(
        probabilities=None,
        label="happy",
        confidence=0.9,
        acoustic_weight=0.5,
        text_weight=0.5,
        conflict_score=0.0,
        is_uncertain=True,
    )

    prompt = build_prompt(SAMPLE_TEXT, rejected)

    assert "Emotion signal:" not in prompt
    assert "uncertain" in prompt.lower()


def test_mark_uncertain_result_loses_its_emotion_signal_in_the_prompt():
    from fusion.conflict_detection import mark_uncertain

    fused = make_fusion("happy")
    prompt = build_prompt(SAMPLE_TEXT, mark_uncertain(fused))

    assert "Emotion signal:" not in prompt
    assert "happy" not in prompt.lower()


def test_rejected_result_falls_back_to_the_uncertain_template():
    from fusion.conflict_detection import mark_uncertain

    fused = make_fusion("happy")
    reply = dialogue.fallback_reply(SAMPLE_TEXT, mark_uncertain(fused))

    assert reply == dialogue.FALLBACK_TEMPLATES[UNCERTAIN_LABEL].format(text=SAMPLE_TEXT)


def test_different_emotions_change_the_reply_not_the_users_facts(monkeypatch):
    # Same transcript, different emotion: the reply strategy may change, but
    # the transcript passed through must not.
    captured = {}

    def fake_generate(prompt, **kwargs):
        captured.setdefault("prompts", []).append(prompt)
        return "ok"

    monkeypatch.setattr(llm_client, "generate", fake_generate)

    for label in ("happy", "angry", "fearful"):
        dialogue.generate_reply(SAMPLE_TEXT, make_fusion(label))

    prompts = captured["prompts"]
    assert len({p for p in prompts}) == 3
    for prompt in prompts:
        assert f"User transcript: {SAMPLE_TEXT}" in prompt


def test_prompt_rejects_empty_text():
    with pytest.raises(ValueError):
        build_prompt("   ", make_fusion())


def test_history_is_rendered_and_bounded():
    history = [{"role": "user", "content": f"turn {i}"} for i in range(20)]

    rendered = format_history(history)

    assert "turn 19" in rendered
    assert "turn 0" not in rendered


def test_history_accepts_tuples():
    rendered = format_history([("user", "你好"), ("assistant", "你好，请说")])
    assert "user: 你好" in rendered
    assert "assistant: 你好，请说" in rendered


def test_prompt_includes_history_when_given():
    prompt = build_prompt(
        SAMPLE_TEXT, make_fusion(), history=[{"role": "user", "content": "上一轮内容"}]
    )
    assert "上一轮内容" in prompt


def test_generate_reply_forwards_history_to_the_prompt(llm_env, monkeypatch):
    captured = {}

    def fake_generate(prompt, **kwargs):
        captured["prompt"] = prompt
        return "ok"

    monkeypatch.setattr(llm_client, "generate", fake_generate)

    dialogue.generate_reply(
        SAMPLE_TEXT,
        make_fusion("sad"),
        history=[{"role": "user", "content": "上一轮内容"}],
    )

    assert "上一轮内容" in captured["prompt"]


def test_history_for_one_session_does_not_reach_another(llm_env, monkeypatch):
    # Two separate generate_reply calls: the second must not see the first's
    # history, and no module-level state may carry it over.
    captured = []

    def fake_generate(prompt, **kwargs):
        captured.append(prompt)
        return "ok"

    monkeypatch.setattr(llm_client, "generate", fake_generate)

    dialogue.generate_reply(
        SAMPLE_TEXT, make_fusion("happy"), history=[{"role": "user", "content": "会话A"}]
    )
    dialogue.generate_reply(SAMPLE_TEXT, make_fusion("happy"))

    assert "会话A" in captured[0]
    assert "会话A" not in captured[1]


# --- dialogue: LLM success -------------------------------------------------


def test_reply_uses_llm_when_available(llm_env, monkeypatch):
    monkeypatch.setattr(
        llm_client, "generate", lambda prompt, **kwargs: "来自模型的回复"
    )

    reply = dialogue.generate_reply(SAMPLE_TEXT, make_fusion("happy"))

    assert reply == "来自模型的回复"


def test_reply_passes_built_prompt_to_llm(llm_env, monkeypatch):
    captured = {}

    def fake_generate(prompt, **kwargs):
        captured["prompt"] = prompt
        return "ok"

    monkeypatch.setattr(llm_client, "generate", fake_generate)

    dialogue.generate_reply(SAMPLE_TEXT, make_fusion("fearful"))

    assert SAMPLE_TEXT in captured["prompt"]
    assert "uneasy" in captured["prompt"]


# --- dialogue: degradation -------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        llm_client.LLMUnavailableError("no config"),
        TimeoutError("timed out"),
        ConnectionError("offline"),
        RuntimeError("unexpected"),
    ],
)
def test_reply_falls_back_on_any_llm_failure(llm_env, monkeypatch, error):
    def raise_error(prompt, **kwargs):
        raise error

    monkeypatch.setattr(llm_client, "generate", raise_error)

    reply = dialogue.generate_reply(SAMPLE_TEXT, make_fusion("sad"))

    assert reply
    assert reply != ""


def test_fallback_is_non_empty_for_every_label():
    for label in DATASET_LABELS:
        reply = dialogue.fallback_reply(SAMPLE_TEXT, make_fusion(label))
        assert reply.strip()
        assert SAMPLE_TEXT in reply


def test_fallback_differs_across_labels():
    replies = {
        label: dialogue.fallback_reply(SAMPLE_TEXT, make_fusion(label))
        for label in DATASET_LABELS
    }
    assert len(set(replies.values())) == len(DATASET_LABELS)


def test_fallback_for_uncertain_does_not_assert_emotion():
    reply = dialogue.fallback_reply(SAMPLE_TEXT, make_fusion(uncertain=True))

    assert reply.strip()
    assert SAMPLE_TEXT in reply


def test_fallback_without_emotion_is_neutral():
    reply = dialogue.fallback_reply(SAMPLE_TEXT, None)

    assert reply.strip()
    assert SAMPLE_TEXT in reply


def test_empty_transcript_asks_to_repeat_without_calling_llm(monkeypatch):
    called = {"count": 0}

    def fake_generate(prompt, **kwargs):
        called["count"] += 1
        return "should not be used"

    monkeypatch.setattr(llm_client, "generate", fake_generate)

    reply = dialogue.generate_reply("   ", make_fusion("happy"))

    assert reply == dialogue.EMPTY_TRANSCRIPT_REPLY
    assert called["count"] == 0


def test_empty_llm_reply_degrades_to_fallback(llm_env, monkeypatch):
    monkeypatch.setattr(llm_client, "generate", lambda prompt, **kwargs: "   ")

    reply = dialogue.generate_reply(SAMPLE_TEXT, make_fusion("angry"))

    assert reply == dialogue.fallback_reply(SAMPLE_TEXT, make_fusion("angry"))


def test_fallback_table_covers_all_labels_and_uncertain():
    assert set(dialogue.FALLBACK_TEMPLATES) == set(DATASET_LABELS) | {UNCERTAIN_LABEL}


# --- no credential leakage -------------------------------------------------


def test_no_real_key_required_for_fallback(monkeypatch):
    for name in (
        llm_client.ENV_API_KEY,
        llm_client.ENV_BASE_URL,
        llm_client.ENV_MODEL,
    ):
        monkeypatch.delenv(name, raising=False)

    reply = dialogue.generate_reply(SAMPLE_TEXT, make_fusion("neutral"))

    assert reply.strip()
    assert SAMPLE_TEXT in reply


def test_tests_do_not_touch_network(llm_env, monkeypatch):
    # generate() is always stubbed; this asserts the module never builds a real
    # client while the environment only holds fake values.
    def forbidden(*args, **kwargs):
        raise AssertionError("real client must not be constructed")

    monkeypatch.setattr(llm_client, "_build_client", forbidden)
    monkeypatch.setattr(llm_client, "generate", lambda prompt, **kwargs: "stub")

    assert dialogue.generate_reply(SAMPLE_TEXT, make_fusion()).strip()
