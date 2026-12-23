# Voice response latency

Use the [desktop Python environment and local models](../../client/README.md). Run from the repository root with one or more spoken WAVs. Trim trailing silence consistently because the final input block defines the stop time.

```powershell
python -m experiments.evaluate_latency models/kokoro-preview.wav --warmup 1 --repeat 3 --output experiments/results/latency.json
```

The default uses local rule replies even when credentials exist. Add `--online` only for inputs approved for sending to your configured LLM. Online failures count as failed turns. Each input starts with empty history and automatic transcript acceptance. Each round processes all inputs in order.

## Reading the JSON

- `end_to_end` measures elapsed milliseconds from delivery of the last input block until the first output PCM block is ready in memory. The benchmark loads VAD and ASR before replay, feeds 100 ms blocks at real-time speed, and runs the desktop decoder. It excludes manual review, Electron IPC, output device buffering and playback duration. It does not measure audible onset.
- `asr_finalization` measures the wait after input stops. `asr_committed` sums inference times of accepted final segments, excluding temporary previews. Inference can overlap recording. Do not add this value to the end-to-end total.
- `acoustic`, `semantic`, `fusion`, `dialogue`, `tts` and `pcm_read` time individual operations. Online `llm` time is included in `dialogue`. TTS generates the full WAV before reading it. Compare similar reply lengths using `reply_chars`.
- `summary_ms` reports count, mean, median (P50) and P95 by available branches. An unavailable branch's stage time measures its attempted execution. Only `both` represents dual-branch processing. Use more than a few repeats for meaningful tail estimates.
- `turns` includes warmups and failures, excluded from summaries. Input indices are zero-based in command order. The report omits audio, transcripts and reply text. The command exits nonzero if any measured turn fails. Without warmup, first-use loading of downstream models can affect the first turn.
