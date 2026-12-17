"""Worker-side speech tests. No audio device, model weights or LLM credentials."""

from threading import Event

import numpy as np

from core.schemas import AudioSample
from interaction.speech import decode, respond, spectrum


def test_preview_replaced_not_appended():
    sample = AudioSample(np.ones(16000, dtype=np.float32))

    class Blocks:
        parts = iter([sample.waveform, None])

        def get(self):
            return next(self.parts)

        def empty(self):
            return True

    class Vad:
        def feed(self, _):
            return []

        def preview(self):
            return sample

        def finish(self):
            return [sample]

    class ASR:
        texts = iter(["临时", "完整句子"])

        def recognize(self, _):
            return next(self.texts)

    events = []
    results = decode(Blocks(), Event(), lambda k, v: events.append(v), Vad(), ASR())
    assert events == ["临时", "完整句子"]
    assert [r["text"] for r in results] == ["完整句子"]


def test_spectrum_responds_to_pitch():
    def peak(hz):
        return np.argmax(spectrum(np.sin(np.arange(1600) * 2 * np.pi * hz / 16000) * 0.1))

    assert peak(240) < peak(2000)
    assert not any(spectrum(np.zeros(1600)))


def test_reply_uses_corrected_text_and_history(monkeypatch):
    from core.pipeline import unavailable_emotion
    from interaction import llm_client

    prompts, events = [], []
    monkeypatch.setattr("interaction.speech.predict_text", lambda text: unavailable_emotion())
    monkeypatch.setattr(llm_client, "generate", lambda prompt: prompts.append(prompt) or "好。")
    respond(
        "修改后的内容",
        [{"role": "user", "content": "上一句"}],
        lambda kind, data: events.append((kind, data)),
    )
    assert "user: 上一句" in prompts[0] and "User transcript: 修改后的内容" in prompts[0]
    assert events[0][0] == "reply"
    assert events[0][1]["content"] == "好。"
    assert events[0][1]["confidence"] is None


def test_stop_during_model_load_keeps_buffered_audio(monkeypatch):
    from interaction import speech

    stopped = Event()
    events = []

    def capture(receive, stop):
        receive(np.zeros(1600, dtype=np.float32))
        stop.set()

    def load():
        assert stopped.wait(2)
        return None, None

    def decode_buffer(blocks, stop, emit, vad, backend):
        assert stop.is_set()
        assert blocks.get(timeout=2).size == 1600
        assert blocks.get(timeout=2) is None
        return [{"text": "完整录音"}]

    monkeypatch.setattr(speech, "capture_microphone", capture)
    monkeypatch.setattr(speech, "recognizer", load)
    monkeypatch.setattr(speech, "decode", decode_buffer)
    speech.record(stopped, lambda kind, data: events.append((kind, data)))
    assert events[-1] == ("review", [{"text": "完整录音"}])


def test_failed_preload_can_retry():
    from interaction.worker import preload

    events = []

    def fail():
        raise FileNotFoundError()

    for load in (fail, lambda: None):
        preload(load, lambda kind, data: events.append(kind))
    assert events == ["unavailable", "ready"]
