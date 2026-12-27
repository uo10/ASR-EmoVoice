"""Exercise the optional scoped protocol without accessing a microphone or model."""
import io
import json
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from core import pipeline
from core.pipeline import unavailable_emotion
from core.schemas import AudioSample, DATASET_LABELS
from interaction import speech, worker


SCOPE = {"session_id": "a", "request_id": "1"}


def test_scoped_protocol(monkeypatch):
    sample = AudioSample(np.arange(24, dtype="float32"))
    captured = Event()
    received = []
    done = Event()
    output = io.StringIO()

    def record(stop, emit, *, retain, cancelled):
        assert stop.wait(2)
        retain(sample)
        emit("review", [{"text": "原文"}])
        captured.set()

    def respond(text, history, emit, *, audio, cancelled):
        assert not cancelled.is_set()
        received.append((text, history, audio))
        emit("reply", {"content": "好"})
        return "好", "sad"

    def speak(text, stop, emit, *, emotion, notify_start):
        assert emotion == "sad"
        assert notify_start
        emit("playback_started")
        done.set()

    def lines():
        yield "bad json"
        yield json.dumps(["record", SCOPE])
        yield json.dumps(["stop", SCOPE])
        assert captured.wait(3)
        reply = {**SCOPE, "history": [], "text": "校对文本"}
        yield json.dumps(["reply", {**reply, "session_id": "b"}])
        yield json.dumps(["reply", reply])
        assert done.wait(3)
        yield json.dumps(["reply", reply])

    monkeypatch.setattr(sys, "stdin", lines())
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(worker, "preload", lambda *_: None)
    for func in (record, respond, speak):
        monkeypatch.setattr(speech, func.__name__, func)
    worker.main()
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert received == [("校对文本", [], sample)]
    assert events[0][0] == "error"
    assert events[2][0] == "error" and events[2][2]["session_id"] == "b"
    assert [event[0] for event in events if event[-1] == SCOPE and event[0] != "error"] == [
        "review", "reply", "playback_started", "done"
    ]
    assert sum(event[0] == "error" for event in events) == 3


@pytest.mark.parametrize("late", [True, False])
def test_cancel_drops_even_late_samples(late):
    turn = worker.Turn(SCOPE)
    if late:
        turn.cancel()
    turn.retain(AudioSample(np.ones(8)))
    turn.cancel()
    assert turn.stop.is_set() and turn.cancelled.is_set()
    assert turn.take() is None


def test_capture_preserves_silence_and_emits_contract(monkeypatch):
    raw = np.array([0.0, 0.2, -0.1, 0.0], dtype=np.float32)
    samples, events = [], {}

    def capture(receive, stop):
        receive(raw[:2])
        receive(raw[2:])
        stop.set()

    monkeypatch.setattr(speech, "capture_microphone", capture)
    monkeypatch.setattr(speech, "recognizer", lambda: (None, None))
    monkeypatch.setattr(speech, "decode", lambda *_: [{"text": "你好"}])
    speech.record(Event(), lambda *_: None, retain=samples.append, cancelled=Event())
    assert len(samples) == 1 and samples[0].sample_rate == 16000
    np.testing.assert_array_equal(samples[0].waveform, raw)

    def acoustic(audio):
        assert audio is samples[0]
        return unavailable_emotion()

    monkeypatch.setattr(pipeline, "_acoustic_stage", acoustic)
    monkeypatch.setattr(pipeline, "_text_stage", lambda _: unavailable_emotion())
    monkeypatch.setattr(pipeline, "generate_reply", lambda *_: "好")
    speech.respond("你好", [], lambda k, v: events.update({k: v}), audio=samples[0])
    analysis = events["analysis"]
    assert analysis["labels"] == list(DATASET_LABELS)
    assert analysis["acoustic"]["probabilities"] is None
    assert analysis["fusion"]["is_uncertain"]
    json.dumps(events, allow_nan=False)


def test_playback_events_and_file_cleanup(tmp_path, monkeypatch):
    import soundfile as sf
    from interaction import tts

    path = tmp_path / "test.wav"
    sf.write(path, np.ones(1600, dtype="float32") * 0.1, 16000)
    stop, events = Event(), []

    class Output:
        def __init__(self, **_):
            pass

        def __enter__(self):
            events.append("open")
            return self

        def write(self, _):
            events.append("write")
            stop.set()

        def abort(self):
            events.append("abort")

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(tts, "synthesize", lambda text, emotion: str(path))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=Output))
    speech.speak("好", stop, lambda k, *_: events.append(k), notify_start=True)
    assert events == ["open", "playback_started", "spectrum", "write", "abort"]
    assert not path.exists()


def test_cancel_during_analysis_prevents_llm(monkeypatch):
    cancelled = Event()

    def predict(_):
        cancelled.set()
        return unavailable_emotion()

    monkeypatch.setattr(pipeline, "_text_stage", predict)
    monkeypatch.setattr(pipeline, "generate_reply", lambda *_: pytest.fail("cancelled"))
    assert speech.respond("你好", [], lambda *_: None, cancelled=cancelled) is None


def test_upload_command_retains_audio_and_runs_reply(monkeypatch):
    sample = AudioSample(np.ones(3200, dtype="float32") * 0.1)
    uploaded = Event()
    received = []
    done = Event()
    output = io.StringIO()

    def transcribe_file(path, emit, *, retain, cancelled):
        assert path == "sample.wav"
        assert not cancelled.is_set()
        retain(sample)
        emit("review", [{"text": "上传识别文本", "latency_ms": 12.0, "available": True}])
        uploaded.set()

    def respond(text, history, emit, *, audio, cancelled):
        received.append((text, history, audio))
        emit("reply", {"content": "收到"})
        done.set()
        return "收到", None

    def lines():
        yield json.dumps(["upload", {**SCOPE, "path": "sample.wav"}])
        assert uploaded.wait(3)
        yield json.dumps(["reply", {**SCOPE, "history": [], "text": "上传识别文本", "play": False}])
        assert done.wait(3)

    monkeypatch.setattr(sys, "stdin", lines())
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(worker, "preload", lambda *_: None)
    monkeypatch.setattr(speech, "transcribe_file", transcribe_file)
    monkeypatch.setattr(speech, "respond", respond)
    worker.main()
    events = [json.loads(line) for line in output.getvalue().splitlines()]
    assert received == [("上传识别文本", [], sample)]
    assert [e[0] for e in events if e[-1] == SCOPE] == ["review", "reply", "done"]


def test_transcribe_file_fallback_and_errors(tmp_path, monkeypatch):
    import soundfile as sf
    from core.schemas import ASRResult

    events = []
    speech.transcribe_file(str(tmp_path / "missing.wav"), lambda k, v=None: events.append((k, v)))
    assert events[-1][0] == "error"

    wav = tmp_path / "ok.wav"
    sf.write(wav, np.sin(np.linspace(0, 40, 3200, dtype=np.float32)) * 0.2, 16000)

    class EmptyVad:
        def feed(self, _):
            return []

        def finish(self):
            return []

    retained = []
    events.clear()
    monkeypatch.setattr(speech, "recognizer", lambda: (EmptyVad(), object()))
    monkeypatch.setattr(
        speech,
        "transcribe",
        lambda audio, backend=None: ASRResult(text="直接转写", latency_ms=5.0, available=True),
    )
    speech.transcribe_file(str(wav), lambda k, v=None: events.append((k, v)), retain=retained.append)
    assert len(retained) == 1
    assert any(k == "review" and v[0]["text"] == "直接转写" for k, v in events)
