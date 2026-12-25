import json

import numpy as np
import pytest
import soundfile as sf

from audio.vad import FsmnSpeechSegmenter
from core.schemas import AudioSample, EmotionResult
from experiments import evaluate_latency as latency


def test_vad_preview_does_not_modify_final_segment():
    class Model:
        def generate(self, **kwargs):
            return [] if kwargs["is_final"] else [{"value": [[50, -1]]}]

    vad = FsmnSpeechSegmenter(Model())
    assert vad.preview() is None
    audio = np.ones(3200, dtype=np.float32)
    assert not vad.feed(audio)
    preview = vad.preview()
    assert len(preview.waveform) == 2400
    preview.waveform[:] = 0
    final, = vad.finish()
    np.testing.assert_array_equal(final.waveform, audio[800:])
    assert vad.preview() is None


def test_statistics_separate_modes_failures_and_warmup(monkeypatch):
    values = iter([1000, 10, 30, 50, None])

    def measure(path, online):
        value = next(values)
        if value is None:
            raise ValueError("private transcript")
        return {"branches": "both" if value == 50 else "semantic", "ms": {"end_to_end": value}}

    monkeypatch.setattr(latency, "measure", measure)
    report = latency.evaluate(["private.wav"], repeat=4, warmup=1)
    assert report["attempts"] == 4 and report["failures"] == 1
    assert "private" not in json.dumps(report)
    assert report["summary_ms"]["semantic"]["end_to_end"] == {
        "n": 2, "mean": 20, "p50": 20, "p95": 29,
    }
    assert report["summary_ms"]["both"]["end_to_end"]["n"] == 1


@pytest.mark.parametrize("online", [False, True])
def test_replay_timing_and_cleanup(monkeypatch, tmp_path, online):
    clock = [0.0]
    monkeypatch.setattr(latency, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(latency, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    sample = AudioSample(np.ones(3200, dtype=np.float32))
    monkeypatch.setattr(latency, "preprocess", lambda path: sample)
    monkeypatch.setattr(latency.speech, "recognizer", lambda: None)

    def record(stop, emit, source):
        blocks = []
        source(blocks.append, stop=stop)
        assert len(blocks) == 2 and stop.is_set()
        clock[0] += 0.02
        emit("review", [{"text": "你好", "latency_ms": 150}])

    def generate(prompt):
        assert online
        clock[0] += 0.03
        return "你好"

    output = tmp_path / "output.wav"

    def synthesize(text, emotion):
        sf.write(output, sample.waveform, 16000)
        clock[0] += 0.05
        return str(output)

    monkeypatch.setattr(latency.speech, "record", record)
    monkeypatch.setattr(latency.llm_client, "generate", generate)
    pipeline = latency.pipeline
    monkeypatch.setattr(pipeline, "_acoustic_stage", lambda x: pipeline.unavailable_emotion())
    monkeypatch.setattr(pipeline, "_text_stage", lambda x: EmotionResult(
        probabilities=np.array([1., 0, 0, 0, 0, 0, 0]), label="happy",
        confidence=1., latency_ms=1.,
    ))
    monkeypatch.setattr(pipeline, "_tts_stage", synthesize)
    result = latency.measure("input.wav", online)
    assert result["branches"] == "semantic"
    times = result["ms"]
    assert times["end_to_end"] == pytest.approx(100 if online else 70)
    assert times["asr_finalization"] == pytest.approx(20)
    assert times["asr_committed"] == 150
    assert {"fusion", "tts", "semantic", "acoustic", "dialogue", "pcm_read"} <= times.keys()
    assert ("llm" in times) == online
    assert not output.exists()
