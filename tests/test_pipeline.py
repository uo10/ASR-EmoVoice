"""Tests for the end-to-end pipeline. Owner: A.

All member modules are monkeypatched, so no audio file, model or network call is
required. The tests verify degradation behaviour, not model quality.
"""

import numpy as np
import pytest

from core import pipeline
from core.schemas import (
    DATASET_LABELS,
    NUM_CLASSES,
    UNCERTAIN_LABEL,
    ASRResult,
    AudioSample,
    EmotionResult,
    FusionResult,
)

TEXT = "明天要交报告"


# --- helpers ---------------------------------------------------------------


def make_audio() -> AudioSample:
    return AudioSample(np.zeros(16000, dtype=np.float32), 16000)


def make_emotion(label: str = "happy", *, confidence: float = 0.9) -> EmotionResult:
    probabilities = np.zeros(NUM_CLASSES)
    probabilities[DATASET_LABELS.index(label)] = confidence
    probabilities[(DATASET_LABELS.index(label) + 1) % NUM_CLASSES] = 1.0 - confidence
    return EmotionResult(
        probabilities=probabilities,
        label=label,
        confidence=confidence,
        latency_ms=1.0,
        available=True,
    )


@pytest.fixture
def stub_stages(monkeypatch):
    """Replace every member module with a working stub."""

    def fake_preprocess(path):
        return make_audio()

    def fake_acoustic(audio):
        return make_emotion("angry")

    def fake_asr(audio):
        return ASRResult(text=TEXT, latency_ms=1.0, available=True)

    def fake_text(text):
        return make_emotion("sad")

    def fake_tts(reply, emotion):
        return "out/audio.mp3"

    monkeypatch.setattr(pipeline, "_preprocess", fake_preprocess)
    monkeypatch.setattr(pipeline, "_acoustic_stage", fake_acoustic)
    monkeypatch.setattr(pipeline, "_asr_stage", fake_asr)
    monkeypatch.setattr(pipeline, "_text_stage", fake_text)
    monkeypatch.setattr(pipeline, "_tts_stage", fake_tts)

    from interaction import llm_client

    monkeypatch.setattr(
        llm_client, "generate", lambda prompt, **kwargs: "这是回复"
    )
    return monkeypatch


# --- happy path ------------------------------------------------------------


def test_full_turn_returns_complete_result(stub_stages):
    calls = []

    def capture(reply, emotion):
        calls.append((reply, emotion))
        return "out/audio.mp3"

    stub_stages.setattr(pipeline, "_tts_stage", capture)
    result = pipeline.process_audio("dummy.wav")

    assert result.asr.available is True
    assert result.asr.text == TEXT
    assert result.acoustic.available is True
    assert result.acoustic.label == "angry"
    assert result.semantic.available is True
    assert result.semantic.label == "sad"
    assert result.fusion.probabilities is not None
    assert result.fusion.is_uncertain is False
    assert result.reply
    assert calls == [(result.reply, result.fusion.label)]
    assert result.audio_path == "out/audio.mp3"


def test_fusion_uses_both_branches(stub_stages):
    # config.yaml defaults to the validation-selected fixed weight 0.2.
    import yaml

    alpha = yaml.safe_load(pipeline.CONFIG_PATH.read_text(encoding="utf-8"))["fusion"][
        "fixed_acoustic_weight"
    ]
    result = pipeline.process_audio("dummy.wav")

    assert result.fusion.acoustic_weight == alpha
    assert result.fusion.text_weight == pytest.approx(1.0 - alpha)
    assert result.acoustic.probabilities is not None
    assert result.semantic.probabilities is not None
    expected = alpha * result.acoustic.probabilities + (1.0 - alpha) * result.semantic.probabilities
    assert result.fusion.probabilities is not None
    assert np.allclose(result.fusion.probabilities, expected)


@pytest.mark.parametrize(
    "mode,rule,rejected",
    [
        ("adaptive", "", False),
        ("adaptive", "conflict_threshold: 0.1", True),
        ("fixed", "rejection_threshold: 0.95", True),
        ("fixed", "", False),
    ],
)
def test_file_and_reviewed_turn_share_fusion_and_rejection(
    stub_stages, tmp_path, mode, rule, rejected
):
    from interaction.speech import respond

    config = tmp_path / "config.yaml"
    config.write_text(
        f"fusion:\n  mode: {mode}\n  fixed_acoustic_weight: 0.25\n"
        f"  epsilon: 0.000001\n  {rule}\n",
        encoding="utf-8",
    )
    stub_stages.setattr(pipeline, "CONFIG_PATH", config)
    stub_stages.setattr(
        pipeline, "_acoustic_stage", lambda _: make_emotion("angry", confidence=1.0)
    )
    dialogue = []

    def reply(text, fusion, history):
        dialogue.append((text, fusion.is_uncertain))
        return "好"

    stub_stages.setattr(pipeline, "generate_reply", reply)
    file_result = pipeline.process_audio("dummy.wav")
    fusion = file_result.fusion
    assert fusion.is_uncertain is rejected
    assert fusion.conflict_score > 0.1
    if mode == "adaptive":
        assert fusion.acoustic_weight > 0.5
    else:
        assert fusion.acoustic_weight == 0.25

    def unexpected(*args):
        pytest.fail("The worker must not repeat preprocessing, ASR or synthesis")

    for stage in ("_preprocess", "_asr_stage", "_tts_stage"):
        stub_stages.setattr(pipeline, stage, unexpected)
    events = {}
    respond("校对内容", [], events.__setitem__, audio=make_audio())
    assert dialogue == [(TEXT, rejected), ("校对内容", rejected)]
    assert list(events) == ["analysis", "reply"]
    analysis = events["analysis"]["fusion"]
    assert analysis["is_uncertain"] is rejected
    assert analysis["acoustic_weight"] == fusion.acoustic_weight
    np.testing.assert_allclose(analysis["probabilities"], fusion.probabilities)
    assert events["reply"]["emotion"] == (UNCERTAIN_LABEL if rejected else fusion.label)
    assert events["reply"]["confidence"] == (None if rejected else fusion.confidence)


def test_worker_uses_hubert_acoustic_and_degrades_on_failure(monkeypatch):
    from acoustic import hubert_ser
    from interaction.speech import respond

    audio = make_audio()
    received = []

    def fail(sample):
        received.append(sample)
        raise FileNotFoundError("missing local weights")

    monkeypatch.setattr(hubert_ser, "predict_acoustic", fail)
    monkeypatch.setattr(pipeline, "_text_stage", lambda _: make_emotion("happy"))
    monkeypatch.setattr(pipeline, "generate_reply", lambda *_: "好")
    events = {}
    respond(TEXT, [], events.__setitem__, audio=audio)
    assert len(received) == 1 and received[0] is audio
    assert not events["analysis"]["acoustic"]["available"]
    assert events["analysis"]["fusion"]["text_weight"] == 1
    assert events["reply"]["emotion"] == "happy"


def test_result_is_interaction_result(stub_stages):
    result = pipeline.process_audio("dummy.wav")

    assert isinstance(result, pipeline.InteractionResult)
    assert isinstance(result.fusion, FusionResult)


# --- audio failures --------------------------------------------------------


def test_empty_path_returns_unreadable_without_running_stages(monkeypatch):
    called = {"n": 0}

    def forbidden(path):
        called["n"] += 1
        return make_audio()

    monkeypatch.setattr(pipeline, "_preprocess", forbidden)

    result = pipeline.process_audio("   ")

    assert result.reply == pipeline.UNREADABLE_AUDIO_REPLY
    assert result.asr.available is False
    assert result.acoustic.available is False
    assert result.fusion.probabilities is None
    assert result.fusion.is_uncertain is True
    assert called["n"] == 0


def test_preprocess_failure_degrades_everything(monkeypatch):
    def broken(path):
        raise ValueError("bad audio")

    monkeypatch.setattr(pipeline, "_preprocess", broken)

    result = pipeline.process_audio("broken.wav")

    assert result.reply == pipeline.UNREADABLE_AUDIO_REPLY
    assert result.acoustic.available is False
    assert result.semantic.available is False
    assert result.asr.available is False
    assert result.fusion.is_uncertain is True
    assert result.audio_path is None


# --- acoustic branch failures ---------------------------------------------


def test_acoustic_not_implemented_degrades_to_text_only(stub_stages):
    # A backend that raises must degrade rather than fabricate a prediction.
    stub_stages.setattr(
        pipeline,
        "_acoustic_stage",
        lambda audio: (_ for _ in ()).throw(
            NotImplementedError("TODO: acoustic/traditional_ser.py")
        ),
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.acoustic.available is False
    assert result.acoustic.probabilities is None
    assert result.acoustic.label == UNCERTAIN_LABEL
    assert result.semantic.available is True
    assert result.fusion.probabilities is not None
    assert result.fusion.acoustic_weight == 0.0
    assert result.fusion.text_weight == 1.0
    assert result.fusion.is_uncertain is False
    assert result.reply


def test_acoustic_runtime_error_degrades_to_text_only(stub_stages):
    stub_stages.setattr(
        pipeline, "_acoustic_stage", lambda audio: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.acoustic.available is False
    assert result.fusion.text_weight == 1.0


# --- ASR and text branch failures -----------------------------------------


def test_asr_not_implemented_degrades_to_acoustic_only(stub_stages):
    stub_stages.setattr(
        pipeline,
        "_asr_stage",
        lambda audio: (_ for _ in ()).throw(
            NotImplementedError("TODO: semantic/asr.py")
        ),
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.asr.available is False
    assert result.semantic.available is False
    assert result.semantic.probabilities is None
    assert result.acoustic.available is True
    assert result.fusion.acoustic_weight == 1.0
    assert result.fusion.text_weight == 0.0
    assert result.reply == pipeline.NO_TRANSCRIPT_REPLY


def test_failed_asr_does_not_run_text_branch(stub_stages):
    ran = {"text": 0}

    stub_stages.setattr(
        pipeline,
        "_asr_stage",
        lambda audio: ASRResult(text="", latency_ms=1.0, available=False),
    )

    def spy_text(text):
        ran["text"] += 1
        return make_emotion("sad")

    stub_stages.setattr(pipeline, "_text_stage", spy_text)

    pipeline.process_audio("dummy.wav")

    assert ran["text"] == 0


def test_empty_transcript_does_not_run_text_branch(stub_stages):
    ran = {"text": 0}

    stub_stages.setattr(
        pipeline, "_asr_stage", lambda audio: ASRResult(text="   ", latency_ms=1.0)
    )

    def spy_text(text):
        ran["text"] += 1
        return make_emotion("sad")

    stub_stages.setattr(pipeline, "_text_stage", spy_text)

    result = pipeline.process_audio("dummy.wav")

    assert ran["text"] == 0
    assert result.semantic.available is False


def test_text_branch_failure_keeps_acoustic(stub_stages):
    stub_stages.setattr(
        pipeline,
        "_text_stage",
        lambda text: (_ for _ in ()).throw(
            NotImplementedError("TODO: semantic/text_emotion.py")
        ),
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.semantic.available is False
    assert result.acoustic.available is True
    assert result.fusion.acoustic_weight == 1.0


# --- both branches fail ----------------------------------------------------


def test_both_branches_failing_yields_uncertain_fusion(stub_stages):
    stub_stages.setattr(
        pipeline, "_acoustic_stage", lambda audio: (_ for _ in ()).throw(RuntimeError("a"))
    )
    stub_stages.setattr(
        pipeline, "_text_stage", lambda text: (_ for _ in ()).throw(RuntimeError("t"))
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.fusion.probabilities is None
    assert result.fusion.label == UNCERTAIN_LABEL
    assert result.fusion.is_uncertain is True
    assert result.fusion.acoustic_weight == 0.0
    assert result.fusion.text_weight == 0.0


# --- TTS failures ----------------------------------------------------------


def test_tts_failure_keeps_text_reply(stub_stages):
    stub_stages.setattr(
        pipeline, "_tts_stage", lambda reply, emotion: (_ for _ in ()).throw(
            NotImplementedError("TODO: interaction/tts.py")
        )
    )

    result = pipeline.process_audio("dummy.wav")

    assert result.audio_path is None
    assert result.reply


def test_tts_returning_empty_string_yields_no_audio_path(stub_stages):
    stub_stages.setattr(pipeline, "_tts_stage", lambda reply, emotion: "")

    result = pipeline.process_audio("dummy.wav")

    assert result.audio_path is None
    assert result.reply


# --- history isolation -----------------------------------------------------


def test_history_is_passed_through_without_global_state(stub_stages):
    captured = {}


    def spy_reply(text, emotion, history=None):
        captured["history"] = history
        return "ok"

    stub_stages.setattr(pipeline, "generate_reply", spy_reply)

    pipeline.process_audio("dummy.wav", history=[{"role": "user", "content": "第一轮"}])

    assert captured["history"] == [{"role": "user", "content": "第一轮"}]


def test_two_sessions_do_not_share_history(stub_stages):
    captured = []
    stub_stages.setattr(
        pipeline,
        "generate_reply",
        lambda text, emotion, history=None: captured.append(history) or "ok",
    )

    pipeline.process_audio("a.wav", history=[{"role": "user", "content": "会话A"}])
    pipeline.process_audio("b.wav")

    assert captured[0] == [{"role": "user", "content": "会话A"}]
    assert captured[1] is None


# --- stage timing ----------------------------------------------------------


def test_latency_is_recorded_as_non_negative(stub_stages):
    result = pipeline.process_audio("dummy.wav")

    assert result.asr.latency_ms >= 0
    assert result.acoustic.latency_ms >= 0
    assert result.semantic.latency_ms >= 0


def test_run_stage_reports_failure_without_raising():
    outcome = pipeline._run_stage("x", lambda: (_ for _ in ()).throw(ValueError("nope")))

    assert outcome.ok is False
    assert outcome.value is None
    assert outcome.error is not None
    assert "ValueError" in outcome.error
    assert outcome.latency_ms >= 0


def test_run_stage_reports_success():
    outcome = pipeline._run_stage("x", lambda: 42)

    assert outcome.ok is True
    assert outcome.value == 42
    assert outcome.error is None
