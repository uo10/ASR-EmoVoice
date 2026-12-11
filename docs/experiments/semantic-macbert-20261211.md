# BERT-base and MacBERT on EmotionTalk

This experiment compared Chinese BERT-base, MacBERT-base, and MacBERT-large on seven-class text emotion classification. The input was one cleaned dataset transcript at a time.

## Procedure

1. Use the official EmotionTalk split with 15,413 training, 1,908 validation, and 1,929 test utterances. Fine-tune for four epochs with an effective batch size of 32, a maximum of 128 tokens, and confidence-weighted soft labels (weight 0.2).
2. Reuse the BERT-base baseline at a learning rate of `2e-5` and retain the original MacBERT-large configuration at `1e-5` for comparison. For both MacBERT sizes, try `5e-6`, `1e-5`, and `1.5e-5` with seed 42 and evaluate every half epoch. Select by validation Macro-F1, then repeat the chosen `1.5e-5` setting with seeds 43 and 44.
3. Lock the new settings before evaluating on the test split. The study checked 28 exported model and checkpoint-selection combinations. Reloading each export with its original evaluation batch size reproduced its validation and test predictions.

## Test results

Mean ± sample standard deviation across seeds 42, 43, and 44. All rows use checkpoints selected by validation Macro-F1.

| Model and configuration | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| BERT-base baseline | 47.07% ± 0.45% | 0.3631 ± 0.0081 |
| MacBERT-base, selected configuration | 47.97% ± 0.84% | 0.3701 ± 0.0108 |
| MacBERT-large, original configuration | 49.11% ± 1.30% | 0.3751 ± 0.0013 |
| MacBERT-large, selected configuration | 48.94% ± 1.26% | 0.3751 ± 0.0090 |

MacBERT-base improved on the BERT-base averages by 0.90 percentage points in accuracy and 0.0071 in Macro-F1. Both paired 95% confidence intervals include zero. MacBERT-large had the highest average scores, with little change in Macro-F1 after tuning. The BERT baseline used a different learning rate and micro-batch setup, so the comparison reflects the full training configurations.

## Inference cost

Single-utterance text inference on an RTX 4070 SUPER, using the seed-42 checkpoints. Timings cover tokenization through prediction and exclude ASR.

| Model | Weights (MiB) | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| BERT-base | 390.16 | 6.83 | 8.86 |
| MacBERT-base | 390.16 | 6.90 | 9.12 |
| MacBERT-large | 1241.84 | 12.93 | 15.85 |

MacBERT-base is a practical candidate for testing with real ASR transcripts. Its measured latency is close to BERT-base, and MacBERT-large took about 1.9 times as long at the median. The official test set was used in earlier experiments. These results measure single-utterance classification on dataset transcripts. Performance with ASR errors and conversation history remains to be evaluated separately.

[Experiment protocol](../../experiments/configs/semantic-macbert-20261211.json) · [Metrics by seed and latency](../../experiments/summaries/semantic-macbert-20261211/aggregate_metrics.json) · [Paired comparisons](../../experiments/summaries/semantic-macbert-20261211/paired_comparisons.json) · [Validation decisions](../../experiments/summaries/semantic-macbert-20261211/validation_decisions.json)
