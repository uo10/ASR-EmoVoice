# PR #8 verification evidence

On 2026-12-18, all checks requested in the [fifth blocking comment on PR #8](https://github.com/uo10/ASR-EmoVoice/pull/8) passed locally on Windows. The base revision was `aba9830c5ef28ce9262f179b97e5ef8c5bbca66d`. The worker smoke test used the additional assertions and JSON export in [live_voice.py](../../client/tests/live_voice.py).

## Client

| Check | Result | Evidence |
| --- | --- | --- |
| TypeScript 5.9.3 | PASS | `tsc --noEmit` exited with code 0. |
| Vitest 4.1.12 | PASS | All 5 tests passed, covering interaction state, cancellation, packet validation, SQLite isolation and worker recovery. |
| Electron production build | PASS | Vite built the main process, preload and renderer. Rollup removed unsupported annotations in Zod. |
| Playwright 1.66.0, mock service | PASS | `app.spec.ts` completed in 34.644 s. It exercised recording, review, playback, cancellation, persistence, session isolation and compact layout. |
| Playwright 1.66.0, Python service | PASS | `python.spec.ts` completed in 23.803 s. Electron displayed the ready state after the Python worker loaded VAD and ASR. The test then closed the app. |

The [client results](pr8-client.json) retain the typecheck exit code and selected fields from the Vitest and Playwright JSON reports. Both Playwright cases passed on the first attempt with no skips. The run used Node.js 24.24.0, pnpm 11.25.0 and Electron 45.7.0.

## Real voice inference

The separate [worker report](pr8-voice.json) records one turn through the Python worker. It includes an input SHA-256 digest, event order, model probabilities and audio measurements. The input was a local Kokoro preview WAV. File input replaced microphone capture and an in-memory sink replaced speaker output. The online LLM was disabled.

| Stage | Result | Observation |
| --- | --- | --- |
| FSMN-VAD and Qwen3-ASR-0.6B | PASS | The worker returned a nonempty 27-character transcript for review. |
| MacBERT-base, seed 42 | PASS | The seven probabilities passed the shared distribution checks. The predicted label was `neutral` with confidence 0.52061, matching the largest probability. |
| Kokoro v1.1 INT8, speaker 3 | PASS | Playback delivered 200,695 finite PCM samples at 24 kHz, about 8.36 s, with an absolute peak of 0.4541. |
| Worker protocol | PASS | The worker reached review, analysis, reply, playback start and completion in order. The test counted 57 input and 168 output spectrum frames. |

The optional acoustic emotion branch was **unavailable**. Local `emotion2vec_plus_large` weights were missing and the ModelScope lookup returned HTTP 404. The worker continued with semantic predictions. This run does not establish two-branch fusion quality, physical device behavior or online LLM behavior. The WAV path worked without FFmpeg, and Kokoro skipped two unsupported quotation marks. For ASR accuracy on real speech, see the [paired EmotionTalk evaluation](c2-01.md).

## Reproduce on Windows

Run from the repository root with the client dependencies installed and the Python environment containing the voice dependencies activated. Adjust the model directories to match the local installation. Use a fresh output directory for each Playwright run. The example uses the repository's sibling model and training directories.

```powershell
$env:EMOVOICE_PYTHON = (Get-Command python).Source
$env:EMOVOICE_VAD_DIR = (Resolve-Path ../models/fsmn-vad).Path
$env:EMOVOICE_ASR_MODEL_DIR = (Resolve-Path ../models/Qwen3-ASR-0.6B).Path
$env:EMOVOICE_TEXT_EMOTION_MODEL_DIR = (Resolve-Path ../runs/text_emotion/macbert-study-20261211/macbert-s42-lr1.5e-05-half-epoch/best).Path
$env:EMOVOICE_TTS_MODEL_DIR = (Resolve-Path models/kokoro-int8-multi-lang-v1_1).Path
$env:EMOVOICE_TTS_SPEAKER_ID = '3'
$env:EMOVOICE_LIVE_TEST = '1'
$env:HF_HUB_OFFLINE = '1'
$env:LLM_API_KEY = ''
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force experiments/results/pr8 | Out-Null
Push-Location client
pnpm typecheck
pnpm test
pnpm exec vitest run tests/unit --reporter=json --outputFile=../experiments/results/pr8/unit.json
pnpm e2e --output=playwright-report/pr8-recheck --reporter=json > ../experiments/results/pr8/client.log
Pop-Location
python client/tests/live_voice.py models/kokoro-preview.wav --report experiments/results/pr8/voice.json
```

The E2E script runs the build before Playwright, so the log contains build output before the JSON object. The preview WAV is local and excluded from Git. Any spoken WAV can exercise the same checks, but the transcript length, prediction and playback duration will vary. Keep raw logs, browser profiles, transcripts, recordings and model weights outside version control.
