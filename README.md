# ASR-EmoVoice

ASR-EmoVoice supports Mandarin voice conversations. Qwen3-ASR transcribes speech, MacBERT estimates emotion from the transcript, and a frozen HuBERT Base + SVM model analyzes the waveform. The dialogue system uses the available predictions to adapt its reply. Replies use local Kokoro by default or emotion-aware MiniMax speech when enabled.

## Processing flow

1. Preprocess a recording for the acoustic and ASR paths.
2. Estimate emotion from the waveform and, in parallel, from the ASR transcript.
3. Compare fixed-weight and confidence-based fusion. Every branch scores the same seven expressive emotions in a frozen order: `happy`, `sad`, `angry`, `neutral`, `surprised`, `disgusted`, `fearful`. An unavailable or rejected prediction is reported as `uncertain`, which is a status rather than an eighth class.
4. Generate a reply from the transcript, fused prediction, and dialogue history, then synthesize it for playback.

Predictions describe expressive cues in the audio and transcript. They are not a diagnosis of the speaker's actual mental state, and the dialogue layer treats them as tentative context.

See [the architecture and interface notes](docs/architecture.md) for the shared data structures and module boundaries.

## Text emotion results

On 1,929 EmotionTalk test utterances, the seed-42 MacBERT-base model achieved 47.59% accuracy with human transcripts and 46.50% with Qwen3-ASR transcripts. The character error rate was 7.25%.

- [BERT and MacBERT accuracy and latency](docs/experiments/semantic-macbert-20261211.md)
- [Human and ASR transcript comparison](docs/report/transcript-comparison.md)
- [Desktop client and voice model results](docs/report/desktop-voice-results.md)
- [Measure end-to-end voice latency](docs/experiments/evaluate-latency.md)
- [Training guide](docs/experiments/train-text.md) and [evaluation guide](docs/experiments/evaluate-text.md)

## Emotion label contract

`core/schemas.py` is the single source of truth for labels; import `DATASET_LABELS` from it instead of defining a local label table.

| Item | Contract |
| --- | --- |
| Labels | `DATASET_LABELS = ("happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful")` |
| Class count | `NUM_CLASSES = len(DATASET_LABELS)`, currently 7 |
| Probability vector | Shape `(NUM_CLASSES,)`, finite, nonnegative, sum to 1 within `1e-6` |
| Label vs. vector | `label` equals the argmax; ties resolve to the earliest label in `DATASET_LABELS` |
| Confidence | The maximum probability, i.e. the native probability of the predicted label before any renormalisation. For a backend that emits exactly the seven labels this is `max(probabilities)`; a backend that also emits out-of-scope labels reports `known_mass * max(probabilities)`, so a prediction that only half covers the taxonomy cannot claim high confidence. Entropy-based confidence is computed separately in fusion |
| Unavailable or rejected | `available=False`, `probabilities=None`, `label="uncertain"`, `confidence=0` |
| `uncertain` | A status only. It is never a training class and never a probability column |

`EMOTIONS` remains as an alias for `DATASET_LABELS`. Do not keep a second copy of the label order. A model that cannot cover all seven classes must report the gap explicitly rather than padding missing classes with zeros.

## Local setup

Use Python 3.10. Clone the repository and create an isolated environment.

```console
git clone https://github.com/uo10/ASR-EmoVoice.git
cd ASR-EmoVoice
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install dependencies and run the tests.

```console
python -m pip install -r requirements.txt
python -m pytest tests
```

`requirements.txt` lists initial dependencies. Install compatible versions of PyTorch, torchaudio, and FunASR for your CPU or GPU when developing the model integrations.

Use [`config.yaml`](config.yaml) for shared settings. For optional online services, copy [`.env.example`](.env.example) to a local `.env` and configure your own provider credentials there. Keep credentials, model weights, audio recordings, datasets, and generated results out of Git. `data/metadata.csv` provides the column headers for a manifest. Save populated manifests under `data/processed/` for local use.

## Desktop client

The [Electron client](client/README.md) supports recording, transcript review,
voice replies and local SQLite conversations. Run `pnpm install` and `pnpm dev`
from `client/`. Set `EMOVOICE_MODE=mock` for a device-free demo. The client guide
documents the optional scoped worker protocol, model paths and packaging.

## Speech worker

Install the realtime ASR dependencies with `python -m pip install -r requirements-realtime-asr.txt` and configure local Qwen ASR and FSMN VAD models. Run `python -m interaction.worker` from the repository root to process newline-delimited JSON commands on standard input. Each command is a two-element array containing an action and its payload.

- `["record", {}]` starts microphone capture. Send `["stop", {}]` to finish recording and receive the final transcription in a `review` event.
- `["reply", {"text": "你好", "history": []}]` generates a reply and starts playback. Send `["stop", {}]` to interrupt speech.

Events are written to standard output. Model logs go to standard error. Set `EMOVOICE_ASR_MODEL_DIR` and `EMOVOICE_VAD_DIR` to override model locations.

## MiniMax reply synthesis (optional)

The desktop Python worker and `process_audio()` share the same backend. Set
these variables in PowerShell before launching the client from this directory.
The launcher inherits environment variables and does not load `.env` automatically.

```powershell
$env:EMOVOICE_TTS_PROVIDER = "minimax"
$env:EMOVOICE_TTS_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "MiniMax API key" -AsSecureString)).Password
$env:EMOVOICE_TTS_FALLBACK = "none"
python -c "from interaction.tts import synthesize; print(synthesize('听起来你今天很累，我们慢慢聊。', emotion='sad'))"
$env:EMOVOICE_TTS_FALLBACK = "kokoro"
.\client\launch-local.cmd
```

The smoke test makes a billable request and prints a temporary WAV path.
Delete the file after listening. Use the same Python environment as the worker.
When testing, `none` exposes API errors instead of playing a local voice.
The default fallback requires the Kokoro bundle below. Set the provider back
to `kokoro` to disable online speech entirely.

[MiniMax mainland T2A](https://platform.minimaxi.com/docs/api-reference/speech-t2a-http)
receives the completed assistant reply and voice settings, including the
chosen affect and pace. The TTS request excludes microphone audio and history.
It returns a complete 24 kHz mono WAV before playback begins. Override
`EMOVOICE_TTS_MODEL` (default `speech-2.6-hd`, alternative `speech-2.6-turbo`)
and `EMOVOICE_TTS_VOICE_ID` (default `male-qn-qingse`) in the same shell.

| Fused user emotion | Assistant emotion | Speed multiplier |
| --- | --- | --- |
| happy | happy | 1.05 |
| surprised | surprised | 1.02 |
| sad | calm | 0.90 |
| fearful | calm | 0.92 |
| angry | calm | 0.94 |
| disgusted | calm | 0.97 |
| neutral, uncertain or unavailable | calm | 1.00 |

The multiplier combines with the requested rate within 0.5–2.0.
Local Kokoro uses the requested rate alone.

## Offline reply synthesis

Run these commands from the repository root after installing the dependencies.

```console
python scripts/download_kokoro.py
python -c "from interaction.tts import synthesize; print(synthesize('你好，今天过得怎么样？'))"
```

The first command downloads and verifies the Kokoro v1.1 INT8 bundle. The second
prints the path of a playable mono PCM WAV. No LLM key or GPU is required.
The CPU engine loads on first use and is shared across turns.

`process_audio()` passes the completed LLM or fallback reply to `synthesize()`.
Read `result.audio_path` for playback. If synthesis fails, this field is
`None` and `result.reply` still contains the text. The caller should remove
the temporary WAV after playback or when clearing the session.

Set these environment variables in the launching process to override defaults.

| Variable | Default | Meaning |
| --- | --- | --- |
| `EMOVOICE_TTS_MODEL_DIR` | `models/kokoro-int8-multi-lang-v1_1` | Extracted model directory |
| `EMOVOICE_TTS_SPEAKER_ID` | `3` | [Speaker ID](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html), for example 3 or 58 for Mandarin |

For slower speech use `synthesize(reply, rate="-10%")`. Supported rates range
from `-50%` to `+100%`. Keep `pitch` at its default `+0Hz` because this
backend has no independent pitch control.

## Repository layout

| Path | Purpose |
| --- | --- |
| `core/` | Pipeline orchestration and shared data structures |
| `audio/`, `acoustic/` | Audio preprocessing, acoustic features, and speech emotion recognition |
| `semantic/` | Speech transcription and text emotion recognition |
| `fusion/` | Fixed and adaptive fusion and disagreement detection |
| `interaction/` | Dialogue, LLM access, speech synthesis, and the Python speech worker |
| `data/`, `models/` | Local input and model locations with tracked placeholders |
| `experiments/`, `tests/`, `docs/` | Evaluation, contract checks, and project documentation |

## Evaluation plan

Compare acoustic-only, text-only, fixed-fusion, and adaptive-fusion predictions on the same held-out split. Report macro-F1 over the seven labels, accuracy, and a 7x7 confusion matrix in the frozen label order, with per-class support. Track Chinese character error rate for ASR and latency for the voice interaction. When a fusion variant can abstain, report coverage alongside the accuracy of accepted predictions, and keep those figures separate from full-set accuracy.

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
