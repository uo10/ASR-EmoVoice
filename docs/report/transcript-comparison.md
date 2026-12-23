# Emotion classification with human and Qwen3-ASR transcripts

On the 1,929 utterances in the EmotionTalk test set, MacBERT-base classified 918 correctly with human transcripts and 897 with Qwen3-ASR transcripts. Accuracy fell by **1.09 percentage points** and Macro-F1 by **1.67 percentage points**. Both results use the same seed-42 classifier.

| Split | Transcript source | Available predictions | Full-set accuracy | Full-set Macro-F1 | Character error rate (CER) |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | Human | 1,908 / 1,908 | 52.4633% | 41.8890% | 0% |
| Validation | Qwen3-ASR-0.6B | 1,908 / 1,908 | 49.7904% | 39.7019% | 8.8991% |
| Test | Human | 1,929 / 1,929 | 47.5894% | 36.0015% | 0% |
| Test | Qwen3-ASR-0.6B | 1,928 / 1,929 | 46.5008% | 34.3335% | 7.2543% |

On validation, correct predictions fell from 1,001 to 950 with ASR. Accuracy fell by 2.67 percentage points and Macro-F1 by 2.19 points. Qwen3-ASR produced 3,446 edits across 38,723 normalized reference characters. All utterances yielded predictions.

On the test set, Qwen3-ASR produced 2,963 edits across 40,845 normalized reference characters. One utterance labeled happy yielded an empty transcript and counted as a missed prediction. Macro-F1 gives equal weight to all seven emotions.

## How to read the scores

Both splits use Qwen3-ASR-0.6B and the same MacBERT-base checkpoint selected by validation Macro-F1. The [paired runs](../experiments/evaluate-text.md#compare-human-and-asr-transcripts) used batch size 32 on an RTX 4070 SUPER. The separate batch-size-8 text benchmark can differ slightly because of numerical rounding.

The seven rows in each confusion matrix represent true labels and the columns represent predictions. The matrix counts available predictions only. Add the corresponding `rejected_by_true_class` count to each row sum to recover its full support. For example, the test ASR matrix has 184 predictions for the 185 happy utterances. The missing prediction counts as a false negative for happy in full-set F1.

| Split | Aggregate results | Human confusion matrix | ASR confusion matrix |
| --- | --- | --- | --- |
| Validation | [JSON](transcript-val-metrics.json) | [Human](transcript-val-human.png) | [ASR](transcript-val-asr.png) |
| Test | [JSON](transcript-metrics.json) | [Human](transcript-test-human.png) | [ASR](transcript-test-asr.png) |

## Which test predictions changed?

MacBERT correctly classified 798 utterances with both transcript sources. It classified 120 correctly only with human transcripts and 99 correctly only with ASR transcripts. Both predictions were wrong for the remaining 912 utterances.

| True label | Utterances | Human F1 | ASR F1 |
| --- | ---: | ---: | ---: |
| happy | 185 | 0.3713 | 0.3404 |
| sad | 107 | 0.2466 | 0.2648 |
| angry | 338 | 0.4974 | 0.5019 |
| neutral | 858 | 0.5626 | 0.5700 |
| surprised | 236 | 0.4867 | 0.3261 |
| disgusted | 116 | 0.1333 | 0.2000 |
| fearful | 89 | 0.2222 | 0.2000 |

The largest F1 decline was for **surprised**. Of 236 utterances in this class, MacBERT identified 119 correctly with human transcripts and 68 with ASR transcripts. The number classified as neutral rose from 78 to 118.

## What character error rate misses

Of the 772 utterances with identical normalized transcripts, 90 received different emotion predictions. CER ignores punctuation, spacing and case, while the classifier retains cues such as punctuation. The difference in classification scores therefore reflects more than character errors alone.

The per-class F1 scores above use the full test set, including the missed prediction.
