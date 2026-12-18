# Text emotion classification on EmotionTalk

MacBERT-large achieved the highest mean accuracy (49.11%). Both MacBERT-large configurations reached a mean Macro-F1 of 0.3751. MacBERT-base reached 0.3701 with a median prediction time of 6.90 ms.

## Test results

Scores are means ± sample standard deviations over seeds 42, 43 and 44. Each model classified the same 1,929 human transcripts independently. Validation Macro-F1 determined checkpoint selection.

| Model and configuration | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| BERT-base baseline | 47.07% ± 0.45% | 0.3631 ± 0.0081 |
| MacBERT-base, learning rate 1.5e-5 | 47.97% ± 0.84% | 0.3701 ± 0.0108 |
| MacBERT-large, learning rate 1e-5 | 49.11% ± 1.30% | 0.3751 ± 0.0013 |
| MacBERT-large, learning rate 1.5e-5 | 48.94% ± 1.26% | 0.3751 ± 0.0090 |

MacBERT-base averaged 0.90 percentage points higher accuracy and 0.0071 higher Macro-F1 than BERT-base. The paired 95% confidence intervals included zero for both differences (−0.40 to +2.19 percentage points for accuracy and −0.0107 to +0.0254 for Macro-F1). The comparison covers complete training configurations, including differences in learning rate and micro-batch size.

## Inference cost

Single-utterance text inference on an RTX 4070 SUPER, using the seed-42 checkpoints. Timings cover tokenization through prediction and exclude ASR.

| Model | Weights (MiB) | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| BERT-base | 390.16 | 6.83 | 8.86 |
| MacBERT-base | 390.16 | 6.90 | 9.12 |
| MacBERT-large | 1241.84 | 12.93 | 15.85 |

MacBERT-base and BERT-base differed by 0.07 ms in median latency. MacBERT-large took about 1.9 times as long as MacBERT-base and required over three times as much storage for its weights.

These results cover single utterances without dialogue history. The test split also appears in other experiments. The [transcript comparison](../report/transcript-comparison.md) measures how Qwen3-ASR affects MacBERT-base on the same split.

[Experiment protocol](../../experiments/configs/semantic-macbert-20261211.json) · [Metrics by seed and latency](../../experiments/summaries/semantic-macbert-20261211/aggregate_metrics.json) · [Paired comparisons](../../experiments/summaries/semantic-macbert-20261211/paired_comparisons.json) · [Validation decisions](../../experiments/summaries/semantic-macbert-20261211/validation_decisions.json)
