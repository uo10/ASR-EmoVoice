# Training BERT and MacBERT for EmotionTalk

Run from the repository root in a dedicated Python 3.12 environment. The training requirements pin the study's Windows CUDA 12.8 stack. Place the original `Text.tar` under `data/raw/EmotionTalk/`. Audio is optional.

```sh
python -m pip install -r requirements-text-emotion.txt
python scripts/prepare_emotiontalk.py --skip-extract
python -m scripts.download_text_emotion_weights --model macbert
python -m semantic.train --preset macbert --seed 42 --output-dir experiments/results/text/macbert-s42
```

The downloader pins the source revisions and verifies weight hashes. For offline training, skip the download and pass `--model-dir` pointing to a local pretrained encoder and tokenizer. Both preparation and training accept `--text-tar`. Training reads the shared `data/processed/metadata.csv` (override with `--metadata`) and joins annotations by sample ID. The archive supplies five confidence votes and the original transcript for the same tag cleaning used at inference. Training checks the split assignments and the processed dataset hash against the archived protocol.

Choose a [preset](../../experiments/configs/text-training.json) and use a fresh output directory for every run. Repeat with seeds 42, 43 and 44 on one GPU.

| Training preset | Downloader model | Learning rate | Batch × accumulation | Validation interval |
| --- | --- | ---: | ---: | --- |
| bert | bert | 2e-5 | 16 × 2 | 1 epoch |
| macbert | macbert | 1.5e-5 | 8 × 4 | ½ epoch |
| macbert-large-original | macbert-large | 1e-5 | 8 × 4 | 1 epoch |
| macbert-large | macbert-large | 1.5e-5 | 8 × 4 | ½ epoch |

For the learning rate search, override `--learning-rate` with `5e-6`, `1e-5` and `1.5e-5` for each MacBERT size at seed 42. Compare `selection.json` by validation Macro-F1, accuracy, earlier epoch and then lower learning rate. Each run records its settings in `run_config.json` and exports the tokenizer and classifier to `best/` (Macro-F1) and `best_accuracy/`. Training never runs test inference.

To load an export, set `EMOVOICE_TEXT_EMOTION_MODEL_DIR` to its `best/` path or use the evaluation command below. The loader reads the checkpoint class order from `id2label`, and the text branch reorders scores to match the shared contract. Use `--split test` only after locking model choices. The evaluator uses manifest transcripts, whose handling of malformed tags can differ from the raw study transcripts.

```sh
python -m pip install matplotlib
python -m experiments.evaluate_text --model-dir experiments/results/text/macbert-s42/best --split val --batch-size 8
```

The [training protocol](../../experiments/configs/semantic-macbert-20261211.json) specifies four epochs, an effective batch size of 32, a 128-token limit and a soft-label weight of 0.2. The official split contains 15,413 training, 1,908 validation and 1,929 test utterances.

See the [model comparison](semantic-macbert-20261211.md) for accuracy and latency, and the [evaluation guide](evaluate-text.md) for output formats and transcript sources.
