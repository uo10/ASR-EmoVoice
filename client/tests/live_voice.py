"""Exercise VAD, Qwen3-ASR, MacBERT and Kokoro without audio devices.

Run from the repository root with python client/tests/live_voice.py path/to/example.wav.
Use --report result.json to save metrics without audio or transcript text.
The worker uses a WAV input, an in-memory playback sink and the local reply fallback.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from queue import Queue
from uuid import uuid4

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.schemas import DATASET_LABELS, argmax_label, validate_distribution  # noqa: E402
from interaction import speech, worker  # noqa: E402


def check(path, report=None):
    original = sys.stdout
    events = Queue()
    scope = {"session_id": str(uuid4()), "request_id": str(uuid4())}
    finished = threading.Event()
    written = 0
    peak = 0.0
    sample_rate = None
    evidence = {}

    def capture(receive, stop):
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        samples = soxr.resample(samples.mean(axis=1), rate, 16000)
        for offset in range(0, len(samples), 1600):
            receive(samples[offset : offset + 1600])
        finished.set()
        assert stop.wait(10)

    class Sink:
        def __init__(self, *, samplerate, **_):
            nonlocal sample_rate
            sample_rate = samplerate

        def __enter__(self):
            return self

        def write(self, chunk):
            nonlocal written, peak
            assert np.isfinite(chunk).all()
            peak = max(peak, float(np.max(np.abs(chunk))))
            written += len(chunk)

        def __exit__(self, *_):
            pass

    class Output:
        def write(self, line):
            if line.strip():
                events.put(json.loads(line))

        def flush(self):
            pass

    sequence = []

    def until(kind):
        while True:
            message = events.get(timeout=180)
            if len(message) == 2:
                continue
            name, data, tag = message
            assert tag == scope and name not in ("error", "playback_failed"), message
            if name == "spectrum":
                assert len(data) == 24 and all(0 <= x <= 1 for x in data)
            sequence.append(name)
            if name == kind:
                return data

    def commands():
        yield json.dumps(["record", scope])
        assert finished.wait(30)
        yield json.dumps(["stop", scope])
        transcript = "".join(x["text"] for x in until("review"))
        assert transcript.strip()
        yield json.dumps(["reply", {**scope, "text": transcript, "history": []}])
        analysis = until("analysis")
        semantic = analysis["semantic"]
        assert semantic["available"] and analysis["labels"] == list(DATASET_LABELS)
        probs = validate_distribution(np.asarray(semantic["probabilities"]))
        assert semantic["label"] == argmax_label(probs)
        assert np.isclose(semantic["confidence"], probs.max())
        evidence.update(
            transcript_characters=len(transcript),
            labels=analysis["labels"],
            semantic=semantic,
            acoustic_available=analysis["acoustic"]["available"],
        )
        assert until("reply")["content"]
        until("playback_started")
        until("done")

    os.environ["LLM_API_KEY"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    speech.capture_microphone = capture
    sd.OutputStream = Sink
    stdin = sys.stdin
    try:
        sys.stdin, sys.stdout = commands(), Output()
        worker.main()
    finally:
        sys.stdin, sys.stdout = stdin, original
    assert written > 0 and peak > 0 and sample_rate > 0
    assert "spectrum" in sequence[: sequence.index("review")]
    assert "spectrum" in sequence[sequence.index("playback_started") :]
    if report:
        evidence.update(
            input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            events=[name for name in sequence if name != "spectrum"],
            capture_fft_frames=sequence[: sequence.index("review")].count("spectrum"),
            playback_fft_frames=sequence[sequence.index("playback_started") :].count(
                "spectrum"
            ),
            pcm_samples=written,
            sample_rate_hz=sample_rate,
            peak=peak,
        )
        Path(report).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"OK: {sequence.count('spectrum')} FFT frames, {written} PCM samples",
        file=original,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    check(args.wav, args.report)
