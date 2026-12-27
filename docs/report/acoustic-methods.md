# Acoustic Emotion Recognition: Methods and Experiments

> Owner: B | Protocol: `strict_9to1` (`strict_9to1_v2`, SHA-256 `4c2cf733...`)
> Dataset: EmotionTalk, 7 classes, speaker-independent G-group split
> All numbers in this chapter are recomputed from the archived 14-column
> prediction files of the frozen test split (1,929 utterances).

## 1. Task and data

The acoustic branch predicts one of seven labels in the fixed order
`happy, sad, angry, neutral, surprised, disgusted, fearful` and returns a
probability vector that sums to one (`core/schemas.py`).

EmotionTalk provides 19,250 utterances with a G-group speaker assignment.
Groups are speaker-disjoint at the group level; the official release split is
used verbatim as the main protocol. The evaluation is therefore
**speaker-independent**: no speaker appears in both train and test.

Table 1. Frozen split composition (`strict_9to1_v2`).

| Split | Utterances | Speakers | happy | sad | angry | neutral | surprised | disgusted | fearful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 15,413 | 13 | 1,250 | 953 | 2,980 | 6,275 | 2,240 | 916 | 799 |
| val | 1,908 | 4 | 185 | 123 | 380 | 770 | 236 | 79 | 135 |
| test | 1,929 | 4 | 185 | 107 | 338 | 858 | 236 | 116 | 89 |

Two properties constrain the protocol:

- The test split is imbalanced: neutral is 44.5% and fearful 4.6% (9.6x).
  Accuracy alone is therefore misleading, and Macro-F1 is the primary metric.
- `val` and `test` share speakers 02 and 13 (793 of 1,929 test rows). This is a
  property of the official release, not a split bug. `val` is used only for
  hyper-parameter selection and early stopping; every number reported here is
  computed on `test` once. Parameters chosen on `val` are mildly optimistic for
  `test`, and no claim of speaker-disjoint validation is made.

## 2. Preprocessing

`audio/preprocessing.py` converts every file to mono float32 at 16 kHz:

- multi-channel input is averaged to mono;
- non-16 kHz input is resampled with `scipy.signal.resample_poly` using the
  rational factor (160/441 for 44.1 kHz);
- files that are missing, corrupted, empty, shorter than 0.1 s, non-finite, or
  below the near-silence RMS threshold (1e-4, about -80 dBFS) raise explicitly.

No peak normalisation is applied, so absolute energy is preserved for the RMS
feature.

## 3. Handcrafted features

The handcrafted vector has 89 dimensions. Frame-level statistics use
`n_fft=512`, `win_length=400` (25 ms), `hop_length=160` (10 ms), `n_mels=40`,
and `n_mfcc=13`.

Table 2. The 89-dimensional feature layout.

| Group | Index | Dim | Definition |
| --- | --- | ---: | --- |
| MFCC mean/std | 0-25 | 26 | 13 coefficients x (mean, std) over frames |
| Delta mean/std | 26-51 | 26 | first temporal derivative, width 9 |
| Delta-delta mean/std | 52-77 | 26 | second temporal derivative, width 9 |
| F0 mean/std/min/max | 78-81 | 4 | YIN pitch, voiced frames only, 60-400 Hz |
| RMS mean/std/max | 82-84 | 3 | frame energy |
| ZCR mean/std | 85-86 | 2 | zero-crossing rate |
| Pause ratio/mean | 87-88 | 2 | silent-frame ratio and mean contiguous pause (s) |

A frame is labelled silent when its RMS is below
`max(1e-4, 0.1 x p90(RMS))`. F0 uses a 535-sample YIN window so that 60 Hz
still covers two periods. `StandardScaler` is fit on the train split only and
applied unchanged to val and test.

## 4. Models

### 4.1 MFCC + SVM (78-d) and Full + SVM (89-d)

A `StandardScaler -> SVC(kernel="rbf", class_weight="balanced")` pipeline is
trained on the 89-d vector sliced to `[0:78]` (MFCC and derivatives only) or
`[0:89]`. `C` is selected on val Macro-F1 from `{0.1, 1.0, 10.0}`. Probabilities
come from `predict_proba`.

### 4.2 Full features + RandomForest (diagnostic)

`StandardScaler -> RandomForestClassifier(class_weight="balanced_subsample")`
with `n_estimators` selected on val from `{200, 400}`. It is kept as a baseline
to show that tree ensembles do not transfer across speakers on this dataset.

### 4.3 HuBERT Base (frozen) + SVM

`facebook/hubert-base-ls960` is used as a frozen encoder. For each utterance the
last hidden state is mean-pooled over time into a 768-d vector, and a
`StandardScaler -> SVC(rbf, C=1.0, class_weight="balanced")` classifier is
trained on the 15,413 train utterances. The encoder weights are not updated.

The exported bundle sets `probability=False`; the seven-class distribution is
`softmax(decision_function(x))` after reordering the decision scores into the
canonical label order. The bundle selects the label by argmax of that
distribution (ties resolved by label order), which is the number reported here.
`SVC.predict` instead applies one-vs-one voting and disagrees on 2.4% of test
utterances; that rule would score 0.2110 Macro-F1 but is not the deployed one.
These scores are relative, not calibrated probabilities;
they are suitable for entropy weighting in fusion but must not be reported as
calibrated confidence. Artifacts: `models/hubert_base_ls960/` (360 MB),
`models/acoustic_hubert_svm.joblib` (about 95 MB), exported by
`scripts/export_hubert_svm.py`.

### 4.4 emotion2vec+ zero-shot

`emotion2vec_plus_large` emits nine native labels: the seven shared classes plus
`other` and `<unk>`. Native scores are mapped to the seven shared labels by name.
The seven-class mass is renormalised to a distribution, `quality` records that
mass, and `confidence = max(native shared score) = max(probability) x quality`.
If the native top label is outside the seven classes, or the shared mass is
zero, the sample is rejected: `available=False`, `label="uncertain"`,
`probabilities=None`. No parameter is trained on EmotionTalk.

### 4.5 Fine-tuned negative controls

Two fine-tuning runs are reported only as controls: the last two transformer
blocks plus a new seven-class head, three epochs, batch size 1, learning rate
1e-5, no class weights and no validation-based early stopping. Both collapse to
the majority class (Section 6).

## 5. Evaluation protocol

Let `N` be the number of test utterances, `A` the number with
`available=True`, and `R = N - A` the rejected ones.

- **Accepted metrics** (`accepted_metrics`): computed on the `A` accepted
  samples only. Macro-F1 averages the seven per-class F1 values; classes absent
  from the accepted subset keep their key with support 0.
- **Full-set metrics** (`full_set_metrics`): computed on all `N` samples. A
  rejection counts as an error in accuracy and as a false negative for its true
  class, never as a false positive. This keeps the row comparable with 100%
  coverage systems.
- **Support**: per-class sample counts are reported for both scopes; accepted
  support sums to `A`, full-set support sums to `N`.
- **UA** (unweighted average recall) is the mean of the seven recalls on the
  accepted subset.
- **Confusion matrix**: 7x7 over accepted samples. Rejections are outside the
  matrix and are reported separately per true class.
- **Selection rule**: hyper-parameters are chosen on val Macro-F1; test is
  evaluated once. No test-based tuning is performed.

## 6. Results

Table 3. Strict test results (1,929 utterances, sorted by Macro-F1).

| Model | Acc | Macro-F1 | Weighted-F1 | UA | Full-set Acc | Full-set Macro-F1 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HuBERT Base + SVM** | 24.73 | **20.76** | 25.38 | **25.08** | 24.73 | **20.76** | 100% |
| emotion2vec+ zero-shot | **32.62** | 20.17 | 32.01 | 22.11 | 32.35 | 20.10 | 99.17% (16 rejected) |
| Full 89-d + SVM | 21.00 | 18.43 | 22.31 | 22.78 | 21.00 | 18.43 | 100% |
| MFCC 78-d + SVM | 20.68 | 18.43 | 21.80 | 23.18 | 20.68 | 18.43 | 100% |
| HuBERT fine-tuned | 44.89 | 18.12 | 36.10 | 19.72 | 44.89 | 18.12 | 100% |
| emotion2vec+ fine-tuned | 44.58 | 17.42 | 35.62 | 19.63 | 44.58 | 17.42 | 100% |
| Full 89-d + RandomForest | 45.46 | 13.20 | 32.34 | 16.55 | 45.46 | 13.20 | 100% |
| Always-neutral floor | 44.48 | 8.80 | - | 14.29 | 44.48 | 8.80 | 100% |

Three observations follow directly from Table 3.

1. Accuracy and Macro-F1 disagree. The three highest-accuracy rows are
   majority-class predictors: RandomForest and both fine-tuned variants reach
   44-45% accuracy while leaving several classes at zero recall. Their Macro-F1
   is below the frozen HuBERT + SVM and the zero-shot model.
2. Frozen HuBERT + SVM has the best Macro-F1 and UA. Its accuracy is low
   (24.73%), so it is the primary-metric winner, not the best demo experience.
3. emotion2vec+ zero-shot is the only model that is both untrained on
   EmotionTalk and above 30% accuracy. It rejects 16 samples; counting them as
   errors lowers accuracy from 32.62% to 32.35% and Macro-F1 from 20.17% to
   20.10%.

Table 4. Per-class F1 on the strict test split (accepted samples).

| Class | HuBERT + SVM | emotion2vec+ zero-shot | MFCC 78-d + SVM | Full 89-d + RF |
| --- | ---: | ---: | ---: | ---: |
| happy | 0.178 | 0.218 | 0.151 | 0.000 |
| sad | 0.167 | 0.157 | 0.169 | 0.036 |
| angry | 0.386 | **0.391** | 0.346 | 0.272 |
| neutral | 0.253 | **0.458** | 0.210 | **0.615** |
| surprised | **0.329** | 0.117 | 0.268 | 0.000 |
| disgusted | **0.052** | 0.034 | 0.029 | 0.000 |
| fearful | 0.089 | 0.036 | **0.116** | 0.000 |
| Macro | **0.208** | 0.202 | 0.184 | 0.132 |

The two strong models fail differently. Zero-shot is neutral- and
angry-heavy and nearly ignores surprised (0.117). Frozen HuBERT + SVM spreads
mass more evenly (surprised 0.332, disgusted 0.073) at the cost of lower
neutral F1. RandomForest predicts neutral for almost everything: neutral recall
is about 0.94 and four classes never appear.

Table 5. Feature ablation on the same frozen split (SVM, val-selected).

| Variant | Dim | Acc | Macro-F1 | Note |
| --- | ---: | ---: | ---: | --- |
| Full 89-d | 89 | 21.00 | 0.1843 | baseline |
| Drop RMS + pause | 84 | **28.46** | **0.1952** | best handcrafted variant |
| Full + speaker centering | 89 | 21.41 | 0.1907 | offline diagnostic only |
| Drop F0 (RF only) | 85 | 45.41 | 0.1296 | no effect on RF |

Removing the five RMS/pause dimensions raises accuracy by 7.5 points and
Macro-F1 by 0.011: these dimensions carry speaker and environment noise, and
neutral gains the most (F1 0.226 to 0.415). Speaker centering recovers only part
of the same effect and cannot be deployed, because it needs statistics of the
speaker being tested. F0 has negligible marginal value here.

## 7. Discussion and limitations

- **Absolute performance is low.** Macro-F1 around 0.21 means the acoustic
  branch is a weak signal. In the full system it should be fused with the text
  branch rather than used alone, and the fusion weights should reflect the
  acoustic branch's uncertainty.
- **Speaker variability dominates.** The gap between `random_9to1`
  (speakers shared across splits) and `strict_9to1` is large for HuBERT + SVM:
  Macro-F1 0.285 versus 0.211. Only the strict number should be compared with
  published results.
- **Fine-tuning collapses without rebalancing.** Both fine-tuned variants reach
  44-45% accuracy but zero recall for happy, disgusted and fearful; their low
  Macro-F1 and UA show that accuracy is driven by neutral. Class weighting,
  balanced sampling and early stopping are required before fine-tuning can be
  reconsidered.
- **Rejection semantics matter.** Only emotion2vec+ has native out-of-taxonomy
  mass and therefore a meaningful rejection path (16 samples, 0.83%). The
  handcrafted and HuBERT backends always emit a seven-class distribution;
  `quality=1.0` does not mean the prediction is reliable.
- **Probabilities are not calibrated.** The HuBERT bundle uses
  `softmax(decision_function)`, and the SVM baselines use Platt scaling with
  few samples per class. Entropy-based fusion is acceptable; probabilistic
  claims are not.
- **Validation overlap.** `val` shares speakers 02 and 13 with `test`, so
  val-selected hyper-parameters and fusion weights are mildly optimistic.
  Reports must state this rather than claim a fully speaker-disjoint validation.

## 8. Reproduction

```bash
# handcrafted SVM / RF, HuBERT + SVM, zero-shot, fine-tuned controls
python scripts/redivide_traditional.py --protocol strict_9to1
python scripts/redivide_hubert.py --protocol strict_9to1
python scripts/redivide_zeroshot.py --protocol strict_9to1
python scripts/redivide_finetune.py --protocol strict_9to1
python scripts/redivide_hubert_finetune.py --protocol strict_9to1

# export the delivery classifier
python scripts/export_hubert_svm.py

# recompute accepted/full-set metrics from the archived prediction CSVs
python experiments/refresh_metrics.py --protocol strict_9to1

# contractual checks
python -m pytest -q tests
```

Raw audio, model weights and prediction files are not tracked in Git. The
frozen split manifest and its SHA-256 are recorded in
`experiments/results/redivide/splits/strict_9to1_manifest.json` and handed to
the fusion owner together with the prediction CSVs.

## 9. References

1. W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, A. Mohamed.
   "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction
   of Hidden Units." IEEE/ACM TASLP, 2021. arXiv:2106.07447.
2. Z. Ma, Z. Chen, et al. "emotion2vec: Self-Supervised Pre-Training for Speech
   Emotion Representation." Findings of ACL, 2024. arXiv:2312.15185.
3. C. Cortes, V. Vapnik. "Support-Vector Networks." Machine Learning, 1995.
4. B. McFee, C. Raffel, D. Liang, et al. "librosa: Audio and Music Signal
   Analysis in Python." SciPy, 2015.
5. EmotionTalk dataset, official gated release and its HuggingFace dataset card.
   Cite the dataset card in the final report; the release defines the G-group
   split used here.
