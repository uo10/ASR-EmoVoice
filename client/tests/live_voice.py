"""Optional hardware-free round trip with installed Qwen, VAD and Kokoro models.

Run from the repository root with python client/tests/live_voice.py path/to/example.wav.
The capture and loudspeaker boundaries are replaced. All inference and NDJSON are real.
"""
import json
import os
import sys
import threading
from pathlib import Path
from queue import Queue
from uuid import uuid4

import sounddevice as sd
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from interaction import speech, worker  # noqa: E402


def check(path):
    original = sys.stdout
    events = Queue()
    scope = {"session_id": str(uuid4()), "request_id": str(uuid4())}
    finished = threading.Event()
    written = 0

    def capture(receive, stop):
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        samples = soxr.resample(samples.mean(axis=1), rate, 16000)
        for offset in range(0, len(samples), 1600):
            receive(samples[offset:offset + 1600])
        finished.set()
        assert stop.wait(10)

    class Sink:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def write(self, chunk):
            nonlocal written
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
        until("analysis")
        assert until("reply")["content"]
        until("playback_started")
        until("done")

    os.environ["LLM_API_KEY"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    speech.capture_microphone = capture
    sd.OutputStream = Sink
    sys.stdin, sys.stdout = commands(), Output()
    worker.main()
    assert written > 0
    assert "spectrum" in sequence[:sequence.index("review")]
    assert "spectrum" in sequence[sequence.index("playback_started"):]
    print(f"OK: {sequence.count('spectrum')} FFT frames, {written} PCM samples", file=original)


if __name__ == "__main__":
    check(sys.argv[1])
