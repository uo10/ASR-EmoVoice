"""Replay spoken WAVs at real time and measure stop-to-PCM latency."""

import argparse
import json
from pathlib import Path
from threading import Event
from time import perf_counter, sleep

import numpy as np
import soundfile as sf

from audio.preprocessing import preprocess
from core import pipeline
from interaction import llm_client, speech
from interaction.dialogue import fallback_reply
from interaction.prompt import build_prompt


def measure(path, online=False):
    sample = preprocess(str(path))
    speech.recognizer()  # Match the desktop ready state before starting capture.
    segments = []
    timings = {}
    end = None

    def replay(receive, *, stop):
        nonlocal end
        start = perf_counter()
        for offset in range(0, len(sample.waveform), 1600):
            block = sample.waveform[offset:offset + 1600]
            deadline = start + (offset + len(block)) / sample.sample_rate
            sleep(max(0, deadline - perf_counter()))
            if stop.is_set():
                return
            if offset + len(block) == len(sample.waveform):
                end = perf_counter()
                stop.set()
            receive(block)

    def emit(kind, data=None):
        if kind == "review":
            segments.extend(data)

    speech.record(Event(), emit, source=replay)
    if end is None or not segments:
        raise ValueError("No transcript")
    text = "".join(segment["text"] for segment in segments).strip()
    if not text:
        raise ValueError("Empty transcript")
    timings["asr_finalization"] = (perf_counter() - end) * 1000
    timings["asr_committed"] = sum(segment["latency_ms"] for segment in segments)

    def reply(transcript, fusion, history):
        if not online:
            return fallback_reply(transcript, fusion)
        prompt = build_prompt(transcript, fusion, history)
        start = perf_counter()
        answer = llm_client.generate(prompt)
        timings["llm"] = (perf_counter() - start) * 1000
        return answer

    result = pipeline.process_turn(
        sample, [], reviewed_text=text, synthesize=True, reply_fn=reply,
        timings_ms=timings,
    )
    if not result.audio_path:
        raise RuntimeError("No synthesized audio")
    output = Path(result.audio_path)
    try:
        start = perf_counter()
        pcm, rate = sf.read(output, dtype="float32")
        first = pcm[:rate // 20]
        ready = perf_counter()
        if not first.size or not np.isfinite(pcm).all() or not np.any(pcm):
            raise ValueError("Invalid synthesized audio")
        timings["pcm_read"] = (ready - start) * 1000
        timings["end_to_end"] = (ready - end) * 1000
    finally:
        output.unlink(missing_ok=True)

    acoustic, semantic = result.acoustic.available, result.semantic.available
    if not (acoustic or semantic):
        raise RuntimeError("Both emotion branches unavailable")
    mode = "both" if acoustic and semantic else "acoustic" if acoustic else "semantic"
    return {"branches": mode, "ms": timings, "reply_chars": len(result.reply)}


def summarize(rows):
    groups = {}
    for row in rows:
        if row["warmup"] or "error" in row:
            continue
        group = groups.setdefault(row["branches"], {})
        for name, value in row["ms"].items():
            group.setdefault(name, []).append(value)
    return {
        mode: {
            name: {
                "n": len(values),
                "mean": float(np.mean(values)),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
            }
            for name, values in stages.items()
        }
        for mode, stages in groups.items()
    }


def evaluate(paths, *, repeat=1, warmup=0, online=False):
    if not paths or warmup < 0 or repeat < 1:
        raise ValueError("Provide WAVs, repeat >= 1 and warmup >= 0")
    rows = []
    for run in range(-warmup, repeat):
        for index, path in enumerate(paths):
            row = {"input_index": index, "round": run, "warmup": run < 0}
            try:
                row.update(measure(path, online))
            except Exception as exc:
                # Do not export paths, prompts, transcripts or provider errors.
                row["error"] = type(exc).__name__
            rows.append(row)
    return {
        "reply_mode": "online" if online else "local",
        "endpoint": "last_input_block_to_first_pcm_ready",
        "attempts": len(paths) * repeat,
        "failures": sum("error" in r and not r["warmup"] for r in rows),
        "summary_ms": summarize(rows),
        "turns": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--online", action="store_true",
                        help="Send transcripts and emotion prompts to the configured LLM")
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/results/latency.json"))
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("repeat must be positive and warmup nonnegative")
    if args.online and not llm_client.is_available():
        parser.error("Configure the LLM before using --online")
    if args.output.suffix.lower() != ".json":
        parser.error("Use a .json output file")
    report = evaluate(args.wav, repeat=args.repeat, warmup=args.warmup, online=args.online)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary_ms"], indent=2))
    print(f'{report["failures"]}/{report["attempts"]} failed. Report saved to {args.output}')
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
