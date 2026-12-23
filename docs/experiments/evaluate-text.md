# MacBERT evaluation on EmotionTalk

Run [evaluate_text.py](../../experiments/evaluate_text.py) from the repository root. It scores the human transcripts with a local single-turn checkpoint. No audio, ASR service or training step is required.

See [how human and Qwen3-ASR transcripts affect emotion classification](../report/transcript-comparison.md) on the EmotionTalk validation and test sets.

## Run the evaluation

Use an environment with NumPy, scikit-learn, matplotlib and a PyTorch build for your hardware. Install `transformers==4.57.6` for the original checkpoint. The [BERT and MacBERT comparison](semantic-macbert-20261211.md) used Python 3.12, PyTorch 2.11.0 with CUDA 12.8 and BF16 autocast.

If you already have the acoustic manifest at `data/processed/metadata.csv`, reuse it. Otherwise generate it from the official text archive. The examples assume the dataset and study exports are next to the repository in `Project/`.

```console
python scripts/prepare_emotiontalk.py --text-tar ../Emotiontalk/Text.tar --skip-extract
```

Evaluate the seed-42 MacBERT-base export selected by validation Macro-F1.

```console
python experiments/evaluate_text.py --split val --batch-size 8 --checkpoint ../runs/text_emotion/macbert-study-20261211/macbert-s42-lr1.5e-05-half-epoch/best
python experiments/evaluate_text.py --split test --batch-size 8 --checkpoint ../runs/text_emotion/macbert-study-20261211/macbert-s42-lr1.5e-05-half-epoch/best
```

- `--checkpoint` (also `--model` or `--model-dir`) points to the directory containing the tokenizer, config and model weights. It overrides `EMOVOICE_TEXT_EMOTION_MODEL_DIR`, which defaults to `models/macbert-base-emotion`.
- `--backend macbert`, `--split test`, `--batch-size 8` and `--limit 0` are the defaults. Use `--limit 50` for the first 50 samples in the split. Use `--device cpu` or `--device cuda:0` to override automatic selection.
- `--metadata` selects another manifest. `--results-dir` selects a destination. Use a separate directory for each checkpoint to avoid replacing earlier results.
- Run `python -m pytest -q tests/test_evaluate_text.py tests/test_text_emotion.py` without model weights.

## Use the predictions for fusion

The manifest preserves the relative path without a suffix as `sample_id`. The evaluator sorts by this ID before applying the limit. It checks the official group split with the acoustic preparation script. Validation uses G00001 and G00012. Test uses G00003 and G00015.

Join branches on **`sample_id` and `split`**, check that `y_true` agrees, and check for unmatched IDs if audio feature extraction skipped files. Read the seven `p_*` columns by name in [DATASET_LABELS](../../core/schemas.py) order. Never include `quality` or `confidence` in the probability vector.

The default output prefix is `experiments/results/macbert_<split>`. A positive limit appends `_limit<N>`.

- `_predictions.csv` uses UTF-8 with BOM. The first 14 columns match the acoustic export, with `confidence` appended as the maximum probability. Probabilities retain full precision for the shared sum tolerance. Empty transcripts keep their IDs with `available=False`, blank probabilities, `pred_label=uncertain`, and zero confidence and quality. Their latency measures transcript cleanup and is excluded from model inference totals.
- `_metrics.json` uses the [SER scoring rules](../../experiments/evaluate_ser.py). Both `accepted_metrics` and `full_set_metrics` report accuracy, macro and weighted F1, per-class F1 and support. Accepted metrics also include per-class precision and recall and are `null` when every prediction is unavailable. Macro-F1 averages all seven classes, with zero for undefined scores.
- Each rejection counts as an error and a false negative for its true class in the full set. The aliases `full_accuracy` and `full_macro_f1` mirror the full-set scores. For each label, the row sum in `confusion_matrix` plus `rejected_by_true_class` equals the full-set support. The JSON includes the label order and `scoring` definitions.
- `_confusion.png` counts available predictions in the same seven-class order, with true labels on rows and predictions on columns.

`inference_ms` sums batch times from tokenization through probability transfer to the CPU. It excludes model loading, manifest processing and file output. CSV `latency_ms` divides each batch time among its nonempty transcripts. JSON `mean_latency_ms` averages over all available samples. Use batch size 1 to measure single-utterance latency.

## Effect of label order on tied predictions

The seed-42 MacBERT-base model produced a prediction for every utterance on both splits. The [checkpoint results](../report/semantic-macbert-20261211/aggregate_metrics.json) use the classifier's label order. The evaluator uses the shared label order. Both sets of scores use the same weights, a batch size of 8 and an RTX 4070 SUPER.

| Split | Samples | Accuracy | Macro-F1 | Checkpoint accuracy | Checkpoint Macro-F1 | Inference (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 1,908 | 0.525157 | 0.419721 | 0.525157 | 0.419840 | 2.485 |
| test | 1,929 | 0.475894 | 0.359919 | 0.475376 | 0.359174 | 2.512 |

On one utterance in each split, `happy` and `neutral` tied for the highest probability. The checkpoint order favors `neutral`, while the shared order favors `happy`. The validation label was `disgusted`, so accuracy stayed the same. The test label was `happy`, giving the shared order one additional correct prediction.

## Compare human and ASR transcripts

The [paired evaluator](../../experiments/evaluate_asr.py) requires the matching WAV files, Qwen3-ASR and the same classifier for both transcript sources. Run it from the repository root after preparing the audio and installing the realtime ASR dependencies.

```console
python -m experiments.evaluate_asr --split val --batch-size 32 --device cuda:0 --asr-model ../models/Qwen3-ASR-0.6B --checkpoint ../runs/text_emotion/macbert-study-20261211/macbert-s42-lr1.5e-05-half-epoch/best --results-dir experiments/results/paired-val
python -m experiments.evaluate_asr --split test --batch-size 32 --device cuda:0 --asr-model ../models/Qwen3-ASR-0.6B --checkpoint ../runs/text_emotion/macbert-study-20261211/macbert-s42-lr1.5e-05-half-epoch/best --results-dir experiments/results/paired-test
```

Each run writes `human_confusion.png`, `asr_confusion.png` and `metrics.json` with separate `human` and `asr` groups following the same scoring rules. Keep the per-sample files `transcripts.csv`, `human_predictions.csv` and `asr_predictions.csv` local.

For CER, the evaluator applies Unicode NFKC normalization and case folding, then keeps only letters and numbers. Total character edits across utterances are divided by the total number of reference characters. Empty references contribute insertions. CER is undefined if the entire reference set is empty.
