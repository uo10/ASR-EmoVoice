# EmoVoice desktop client

The Electron client supports Mandarin speech recognition, transcript editing, emotion analysis and spoken replies. A persistent Python worker communicates with the main process over standard input and output. See the [desktop and voice model results](../docs/report/desktop-voice-results.md) for measured behavior.

## Start the client

Use Node.js 24 and pnpm 11. From the `client/` directory, run the following commands.

```powershell
pnpm install --frozen-lockfile
pnpm dev
```

On Windows, `launch-local.cmd` prefers `release/win-unpacked/EmoVoice.exe` and falls back to `pnpm dev`. It preserves existing environment variables and looks for models in the repository and its parent directory. Use the development command to see source changes or rebuild the packaged app.

To try the interface without audio devices or weights, close the running instance and start mock mode in a new PowerShell window.

```powershell
$env:EMOVOICE_MODE = 'mock'
pnpm dev
```

The launcher also accepts `mock`. Mock mode uses fixed transcripts, simulated replies and generated spectra. It does not run Python or use audio devices. Set `EMOVOICE_MODE` to `python` and restart to use the local models.

## Python and models

Install compatible PyTorch, torchaudio and [speech dependencies](../requirements-realtime-asr.txt) in the backend environment. The tested setup used Python 3.12. The client checks for Python in this order.

1. The executable specified by `EMOVOICE_PYTHON`.
2. The backend's `.venv`.
3. On Windows, `%LOCALAPPDATA%\EmoVoice\qwen-asr-venv\Scripts\python.exe`.
4. The system path, using `python` on Windows or `python3` elsewhere.

The backend root is the repository in development and `resources/backend` in a packaged app. Use absolute paths for overrides. ASR and VAD also search the parent directory for matching model folders.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `EMOVOICE_ASR_MODEL_DIR` | `models/Qwen3-ASR-0.6B` | Speech transcription |
| `EMOVOICE_VAD_DIR` | `models/fsmn-vad` | Speech segmentation |
| `EMOVOICE_TEXT_EMOTION_MODEL_DIR` | `models/macbert-base-emotion` | [Seven-class MacBERT checkpoint](../docs/experiments/train-text.md) |
| `EMOVOICE_TTS_MODEL_DIR` | `models/kokoro-int8-multi-lang-v1_1` | Local speech synthesis |
| `EMOVOICE_TTS_SPEAKER_ID` | `3` | Kokoro speaker |

The worker uses local reply rules unless `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` are all set. Online generation sends the confirmed transcript, up to six recent history entries and tone guidance to the configured provider. Python reads credentials from the environment. The client does not load `.env` or expose credentials to the renderer. The text reply remains visible if synthesis or playback fails.

## Controls and storage

- Click the microphone or press Space to start recording. Click the check mark or press Space again to stop. Edit the transcript, press Enter to send or Shift+Enter for a new line. Esc cancels the current operation or stops playback. Ctrl+N opens a new conversation.
- The default view shows the most recent two messages. Expand history to view earlier messages. The speaker switch controls automatic playback for subsequent replies.
- The main process uses `node:sqlite` in Electron's `userData` directory. The unencrypted files `conversations.sqlite` and `demo.sqlite` store separate real and mock histories. The client stores confirmed text and conversation metadata. It excludes draft transcripts and raw recordings. The playback preference lives in local storage.
- Cancelling a reply preserves the confirmed message. Switching conversations cancels pending work. The worker holds one recording in memory until use, cancellation or exit. Playback releases the temporary WAV.
- Recording is limited to five minutes. Transcription, reply generation, synthesis and playback each have a three-minute timeout. Review has no time limit. A timeout clears the turn and restarts the service. The client ignores late events from cancelled operations.

## Worker protocol

The main process assigns the same session and request UUIDs to all commands in a turn. The example uses short identifiers. Each line represents a separate command. Send the reply after the worker emits `review`.

```jsonl
["record",{"session_id":"S","request_id":"R"}]
["stop",{"session_id":"S","request_id":"R"}]
["reply",{"session_id":"S","request_id":"R","text":"Reviewed transcript","history":[],"play":true}]
```

The worker sends scoped events as `[kind, data, {session_id, request_id}]`. Warmup events have two elements. The worker also accepts unscoped commands. A scoped `cancel` discards the current turn or interrupts playback.

Recording produces `spectrum` and `partial` events. Stopping capture flushes the speech detector and returns `review`. The worker pairs the reviewed text with the retained 16 kHz mono recording. MacBERT classifies the text and HuBERT Base + SVM analyzes the recording when available. The [shared pipeline](../core/pipeline.py) can use either available prediction. Label order follows [DATASET_LABELS](../core/schemas.py).

The worker emits `analysis` and `reply`, followed by `playback_started` and spectrum frames if playback is enabled. The `done` event returns the client to idle. Failures appear as `error` or `playback_failed`.

| Module | Responsibility |
| --- | --- |
| `src/main/service.ts` | Python and mock adapters, message framing, processes and timers |
| `src/main/controller.ts`, `library.ts` | Turn validation, history and SQLite |
| `src/preload/index.ts` | Isolated renderer access through open, send and subscribe |
| `src/shared/contracts.ts` | Zod validation for commands, events, 24 spectrum bins, transcripts and predictions |
| `src/renderer/src/machine.ts`, `store.ts` | XState transitions, Zustand state and independent spectrum updates |

## Tests and packaging

Run `pnpm typecheck`, `pnpm test` and `pnpm e2e` in `client/`. Playwright uses isolated profiles and Electron's Chromium. Set `EMOVOICE_LIVE_TEST=1` to include Python worker warmup. Use `pnpm build` and `pnpm start` to preview a build.

Run the Python tests from the repository root. The voice check requires a spoken WAV, FSMN-VAD, Qwen3-ASR, a trained MacBERT checkpoint and Kokoro. It uses file input and an in-memory playback sink, disables online replies and checks the model output and spectrum events.

```powershell
python -m pytest tests -q
python client/tests/live_voice.py models/kokoro-preview.wav --report experiments/results/voice.json
python client/tests/live_voice.py models/kokoro-preview.wav --require-both --report experiments/results/voice-dual.json
```

The default check accepts a semantic-only fallback. For `--require-both`, put the HuBERT encoder configuration and weights in `models/hubert_base_ls960/` and the trusted classifier bundle at `models/acoustic_hubert_svm.joblib`. The check validates both distributions, the weighted fusion, conflict score and the decision passed to dialogue. The report omits transcript and reply text.

For a real upload test in Electron, run these commands in a new PowerShell session from `client/` with the same Python environment active. The test selects the WAV through a simulated file dialog, disables automatic playback and online replies, and checks the seven probabilities in each of the three tabs.

```powershell
$env:EMOVOICE_PYTHON = (Get-Command python).Source
$env:EMOVOICE_LIVE_TEST = '1'
$env:EMOVOICE_LIVE_WAV = '../models/kokoro-preview.wav'
pnpm build
pnpm exec playwright test python.spec.ts
```

Run `pnpm dist` from `client/` to build the platform package under `release/`. The targets are NSIS on Windows, DMG on macOS and AppImage on Linux. The package includes the app, backend source, dependency lists and licenses. Configure Python, dependencies, weights and credentials separately on the target machine. Signing requires a certificate.
