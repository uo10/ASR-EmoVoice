"""Exercise VAD, Qwen3-ASR, MacBERT, optional HuBERT + SVM and Kokoro.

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
from unittest.mock import patch
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.schemas import (  # noqa: E402
    DATASET_LABELS, UNCERTAIN_LABEL, argmax_label, validate_distribution,
)
from fusion.conflict_detection import conflict_score  # noqa: E402
from interaction import speech, worker  # noqa: E402


def validate_analysis(analysis, *, require_both):
    """Verify the serialized predictions and their weighted combination."""
    assert analysis["labels"] == list(DATASET_LABELS), "Unexpected label order"

    def scores(name):
        result = analysis[name]
        p = validate_distribution(result["probabilities"], name)
        assert result["label"] == argmax_label(p), f"{name}: wrong label"
        assert np.isclose(result["confidence"], p.max()), f"{name}: wrong confidence"
        return p

    assert analysis["semantic"]["available"] is True, "MacBERT unavailable"
    text = scores("semantic")
    acoustic = analysis["acoustic"]
    fusion = analysis["fusion"]
    fused = scores("fusion")
    a, t = fusion["acoustic_weight"], fusion["text_weight"]
    assert 0 <= a <= 1 and 0 <= t <= 1 and abs(a + t - 1) <= 1e-6, "Invalid weights"
    if acoustic["available"] is True:
        audio = scores("acoustic")
        expected = a * audio + t * text
        conflict = conflict_score(audio, text)
    else:
        assert not require_both, "HuBERT + SVM unavailable in strict mode"
        assert acoustic["available"] is False and acoustic["probabilities"] is None
        assert acoustic["label"] == UNCERTAIN_LABEL and acoustic["confidence"] == 0
        assert (a, t) == (0, 1), "Invalid fallback weights"
        expected, conflict = text, 0.0
    np.testing.assert_allclose(fused, expected, atol=1e-6, rtol=0)
    assert np.isclose(fusion["conflict_score"], conflict), "Invalid conflict score"


def check(path, report=None, *, require_both=False):
    import sounddevice as sd
    import soundfile as sf
    import soxr

    if not __debug__:
        raise RuntimeError("Run without -O so validation assertions are enabled")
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
        validate_analysis(analysis, require_both=require_both)
        fusion = analysis["fusion"]
        reply = until("reply")
        dialogue.assert_called_once()
        text, decision, _ = dialogue.call_args.args
        assert text == transcript and speech._wire_result(decision) == fusion
        uncertain = fusion["is_uncertain"]
        assert reply["content"].strip()
        assert reply["emotion"] == (UNCERTAIN_LABEL if uncertain else fusion["label"])
        assert reply["confidence"] == (None if uncertain else fusion["confidence"])
        evidence.update(
            require_both=require_both,
            transcript_characters=len(transcript),
            **analysis,
            acoustic_available=analysis["acoustic"]["available"],
            reply_emotion=reply["emotion"],
            reply_confidence=reply["confidence"],
        )
        until("playback_started")
        until("done")

    with (
        patch.dict(os.environ, LLM_API_KEY="", HF_HUB_OFFLINE="1"),
        patch.object(speech, "capture_microphone", capture),
        patch.object(sd, "OutputStream", Sink),
        patch.object(
            speech.pipeline, "generate_reply", wraps=speech.pipeline.generate_reply
        ) as dialogue,
        patch.object(sys, "stdin", commands()),
        patch.object(sys, "stdout", Output()),
    ):
        worker.main()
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
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(
        f"OK: acoustic={evidence['acoustic_available']}, "
        f"{sequence.count('spectrum')} FFT frames, {written} PCM samples",
        file=original,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--require-both", action="store_true",
        help="Fail if HuBERT + SVM or MacBERT is unavailable",
    )
    args = parser.parse_args()
    check(args.wav, args.report, require_both=args.require_both)
