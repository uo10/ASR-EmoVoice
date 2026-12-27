"""Offline checks for the dialogue -> Kokoro -> WAV boundary."""

import io
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf

from core import pipeline
from core.schemas import ASRResult
from interaction import llm_client, minimax, tts


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("EMOVOICE_TTS_PROVIDER", "kokoro")
    calls = []

    def generate(text, *, sid, speed):
        calls.append((text, sid, speed))
        return SimpleNamespace(samples=[0.25, -0.25] * 120)

    stub = SimpleNamespace(generate=generate, num_speakers=103, sample_rate=24000)
    monkeypatch.setattr(tts, "_load_engine", lambda _: stub)
    monkeypatch.setattr(tts.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("EMOVOICE_TTS_SPEAKER_ID", "3")
    return stub, calls


def test_long_reply_preserves_text_and_writes_unique_wav(engine, monkeypatch):
    _, calls = engine
    monkeypatch.setenv("EMOVOICE_TTS_SPEAKER_ID", "58")
    text = "我们先从最简单的一步开始。" * 12
    path = tts.synthesize(text, rate="-10%")
    assert "".join(part for part, _, _ in calls) == text
    assert len(calls) > 1
    assert all(sid == 58 and speed == 0.9 for _, sid, speed in calls)
    samples, rate = sf.read(path)
    assert rate == 24000
    assert samples.shape == (240 * len(calls),)
    assert sf.info(path).subtype == "PCM_16"
    assert path != tts.synthesize("下一条回复。")


@pytest.mark.parametrize("kwargs", [
    {"text": " \n "}, {"text": "你好", "rate": "-100%"},
    {"text": "你好", "rate": "fast"}, {"text": "你好", "pitch": "+5Hz"},
])
def test_bad_input_rejected_before_loading(kwargs, monkeypatch):
    monkeypatch.setattr(tts, "_load_engine", lambda _: pytest.fail("Unexpected model load"))
    with pytest.raises(ValueError):
        tts.synthesize(**kwargs)


def test_missing_bundle(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_kokoro"):
        tts._load_engine(tmp_path)


def test_invalid_speaker(engine, monkeypatch):
    monkeypatch.setenv("EMOVOICE_TTS_SPEAKER_ID", "103")
    with pytest.raises(ValueError, match="Speaker"):
        tts.synthesize("你好")


@pytest.mark.parametrize("llm_reply", ["我在听。\n慢慢说。", ""])
def test_pipeline_reads_llm_or_rule_reply(engine, monkeypatch, tmp_path, llm_reply):
    stub, calls = engine
    monkeypatch.setattr(pipeline, "_preprocess", lambda _: object())
    monkeypatch.setattr(pipeline, "_asr_stage", lambda _: ASRResult(text="你好", available=True))
    monkeypatch.setattr(pipeline, "_acoustic_stage", lambda _: pipeline.unavailable_emotion())
    monkeypatch.setattr(pipeline, "_text_stage", lambda _: pipeline.unavailable_emotion())
    monkeypatch.setattr(llm_client, "generate", lambda prompt: llm_reply)
    result = pipeline.process_audio("in.wav")
    if llm_reply:
        assert result.reply == llm_reply
    else:
        assert "你好" in result.reply
    assert calls == [(" ".join(result.reply.split()), 3, 1.0)]
    assert Path(result.audio_path).is_file()

    stub.generate = lambda *args, **kwargs: SimpleNamespace(samples=[np.nan])
    failed = pipeline.process_audio("in.wav")
    assert failed.reply == result.reply
    assert failed.audio_path is None
    assert list(tmp_path.glob("*.wav")) == [Path(result.audio_path)]


@pytest.fixture
def cloud(engine, monkeypatch):
    monkeypatch.setenv("EMOVOICE_TTS_PROVIDER", "minimax")
    monkeypatch.setenv("EMOVOICE_TTS_API_KEY", "fake-secret")
    monkeypatch.setenv("EMOVOICE_TTS_VOICE_ID", "test-voice")
    monkeypatch.setenv("EMOVOICE_TTS_FALLBACK", "none")
    return engine[1]


@pytest.mark.parametrize("label, affect, speed", [
    ("happy", "happy", 1.05), ("sad", "calm", 0.9), ("angry", "calm", 0.94),
    ("fearful", "calm", 0.92), ("disgusted", "calm", 0.97),
    ("surprised", "surprised", 1.02), ("neutral", "calm", 1), (None, "calm", 1),
])
def test_minimax_wav(cloud, monkeypatch, label, affect, speed):
    text = "今天过得怎么样？" * 20
    buf = io.BytesIO()
    sf.write(buf, [0.2, -0.2], 24000, format="WAV")

    def post(url, *, headers, json, timeout):
        assert url == minimax.URL
        assert headers["Authorization"] == "Bearer fake-secret"
        assert json["text"] == text
        assert json["voice_setting"] == {
            "voice_id": "test-voice", "emotion": affect, "speed": speed,
        }
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "base_resp": {"status_code": 0}, "data": {"audio": buf.getvalue().hex()},
        })

    monkeypatch.setattr(httpx, "post", post)
    path = Path(tts.synthesize(text, emotion=label))
    assert not cloud
    assert sf.info(path).subtype == "PCM_16"
    assert sf.info(path).samplerate == 24000
    assert sf.info(path).frames == 2


@pytest.mark.parametrize("failure", ["timeout", "api", "invalid", "missing"])
def test_minimax_failure(cloud, monkeypatch, failure, tmp_path, caplog):
    def post(url, **kwargs):
        if failure == "timeout":
            raise httpx.ReadTimeout("fake-secret")
        if failure == "missing":
            pytest.fail("Missing key should stop the request")
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "base_resp": {"status_code": 1004 if failure == "api" else 0,
                          "status_msg": "fake-secret"},
            "data": {"audio": "abcd"},
        })

    monkeypatch.setattr(httpx, "post", post)
    if failure == "missing":
        monkeypatch.delenv("EMOVOICE_TTS_API_KEY")
    with pytest.raises(minimax.MiniMaxError):
        tts.synthesize("你好")
    assert not list(tmp_path.glob("*.wav"))
    monkeypatch.setenv("EMOVOICE_TTS_FALLBACK", "kokoro")
    assert Path(tts.synthesize("你好")).exists()
    assert cloud == [("你好", 3, 1.0)]
    assert "fake-secret" not in caplog.text
