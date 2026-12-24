# Acoustic Baseline Results

> Date: 2026-12-08 (commit 2f1f5ba on branch feature/acoustic) | Owner: B
> Dataset: EmotionTalk | Split: G-group speaker-independent (train 15413 / val 1908 / test 1929) | 7-class
> Frozen protocol going forward: `official_9to1` (train 15413 / val 1908 / test 1929), see [split_protocol.md](split_protocol.md). It is the official G split exported verbatim; `val` shares speakers 02 and 13 with `test`, so it is used for early stopping and coarse selection only, and final numbers are reported on `test`.

## Selected acoustic backend

The delivery backend is **HuBERT Base (frozen) + SVM** (`official_9to1` test:
Acc 24.73%, Macro-F1 0.2110, UA 0.2551, coverage 100%). It has the highest
Macro-F1 and UA of the 14 configurations; the classifier is trained on our own
train block rather than using a pretrained head as-is.

| Artifact | Path |
|---|---|
| Frozen encoder | `models/hubert_base_ls960/` (360 MB) |
| Exported classifier | `models/acoustic_hubert_svm.joblib` (~95 MB) |
| Inference entry | `acoustic.hubert_ser.predict_acoustic` |
| Export command | `python scripts/export_hubert_svm.py` |

Caveats for downstream use:

- Accuracy is low (24.73%); the project's primary metric is Macro-F1, but demo
  perception will be weaker than emotion2vec+ zero-shot (32.62% Acc).
- Probabilities are `softmax(decision_function)`, not calibrated probabilities.
  They are valid for entropy weighting but must not be reported as calibrated
  confidence.
- The exported bundle trains on the full official train block (15,413); the
  main protocol's `val` (1,908 rows across speakers 01/02/13/15) is unseen by
  the classifier.
- The main protocol's `val` and `test` share speakers 02 and 13 (793 of 1,929
  test rows). Parameters selected on `val` are therefore slightly optimistic
  for `test`; reports must state this instead of claiming speaker-disjoint
  validation.
- Each utterance runs through a 360 MB transformer; GPU is strongly recommended
  (`EMOVOICE_HUBERT_DEVICE=cpu` forces CPU for smoke tests).

Not selected: emotion2vec+ zero-shot (Acc 32.62 / Macro-F1 0.2017),
emotion2vec+ and HuBERT fine-tuned variants (majority-class collapse), and the
handcrafted SVM/RF baselines (lower Macro-F1). `random_9to1` remains an
upper-bound reference only.

## 1. Pipelines

| ID | Model | Feature | Classifier | Notes |
|---|---|---|---|---|
| P1 | 78-dim MFCC + SVM | MFCC(26) + Δ(26) + ΔΔ(26) | SVM RBF, `class_weight='balanced'`, C∈{0.1,1.0,10.0} grid on val | Reference baseline |
| P2 | 89-dim Full + SVM | 78-dim + F0(4) + RMS(3) + ZCR(2) + Pause(2) | Same SVM as P1 | Tests full handcrafted vector |
| P3 | 89-dim Full + RandomForest | Same 89-dim as P2 | RF, `class_weight='balanced_subsample'`, n_est∈{200,400} grid | Tree-based alternative |
| P4 | emotion2vec+ zero-shot | — | emotion2vec_plus_large (HuggingFace) | Frozen embedding + cosine-sim to class prompt embeddings |

**All four share the exact same split (`official_9to1`: train 15413 / val 1908 / test 1929).** Hyperparameter selection uses val Macro-F1; test is evaluated once with the best val checkpoint. StandardScaler is fit on train only and applied to val/test.

Additional reference: always-predict-neutral baseline computed on the same test split.

## 2. Feature Details

89-dim vector layout:

| Group | Index | Dim | Description |
|---|---|---:|---|
| MFCC mean/std | 0–25 | 26 | 13 MFCC coefficients × 2 statistics, librosa, win_length=400 |
| Δ mean/std | 26–51 | 26 | First-order temporal derivative |
| ΔΔ mean/std | 52–77 | 26 | Second-order temporal derivative |
| F0 mean/std/min/max | 78–81 | 4 | YIN pitch (voiced frames only, fmin=60 fmax=400 Hz) |
| RMS mean/std/max | 82–84 | 3 | Short-frame energy |
| ZCR mean/std | 85–86 | 2 | Zero-crossing rate |
| Pause ratio/mean | 87–88 | 2 | Silence proportion + mean contiguous pause duration |

P1 uses slice [0:78]; P2 and P3 use the full [0:89].

## 3. Test Set Class Distribution

| Class | Count | Ratio |
|---|---:|---:|
| angry | 338 | 17.5% |
| disgusted | 116 | 6.0% |
| fearful | 89 | 4.6% |
| happy | 185 | 9.6% |
| **neutral** | **858** | **44.5%** |
| sad | 107 | 5.5% |
| surprised | 236 | 12.2% |
| **Total** | **1,929** | 100% |

9.6× imbalance between neutral (858) and fearful (89) on the test split. The train split shows 7.7× (neutral 41.1% vs fearful 5.3%).

> **Source of these counts.** The table is computed independently from the split metadata, not copied from a model run. `evaluate_ser.py` exports the same information as `accepted_metrics.per_class_support` in its metrics JSON; that accepted subset equals these counts minus the rejected samples in each class (16 in total for P4).

## 4. Overview Metrics

| Pipeline | val Macro-F1 | test Acc | test Macro-F1 | test Weighted-F1 | Full-set Acc | Full-set Macro-F1 | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **P1** 78-dim MFCC + SVM | 0.2102 | 0.2068 | 0.1843 | 0.2180 | 0.2068 | 0.1843 | 100% |
| **P2** 89-dim Full + SVM | 0.2123 | 0.2100 | **0.1843** | 0.2231 | 0.2100 | **0.1843** | 100% |
| **P3** 89-dim Full + RF | 0.1323 | 0.4546 | 0.1320 | 0.3234 | 0.4546 | 0.1320 | 100% |
| **P4** emotion2vec+ zero-shot | — | 0.3262 | **0.2017** | 0.3201 | 0.3235 | **0.2010** | 99.2% (16 rejected) |
| Always-predict-neutral | — | 0.4448 | 0.0880 | — | 0.4448 | 0.0880 | 100% |

> **Full-set scoring.** `test Acc` / `test Macro-F1` / `test Weighted-F1` are accepted-only: they are computed after dropping unavailable samples. The `Full-set` columns divide by all 1,929 test samples instead: each rejected sample counts as an error in Accuracy, and as a false negative for its true class (never a false positive) in Macro-F1. P1–P3 have 100% coverage, so both column pairs coincide. P4 rejects 16 samples (neutral 9, fearful 2, disgusted 2, happy 1, angry 1, surprised 1), so its accepted-only Acc 32.62% drops to 32.35% on the full set; only the full-set columns are directly comparable with the 100%-coverage rows.

> The always-neutral floor is **Macro-F1 0.0880** (neutral F1 0.6157 contributes 1/7; the other six classes are 0). Its macro recall (UA) is exactly 1/7 = 0.1429 — earlier revisions of this document reported that UA value as the Macro-F1.

**Observations:**

- emotion2vec+ zero-shot has the best Macro-F1 (0.2017 accepted-only, 0.2010 on the full set) despite being fully frozen and speaker-independent.
- 78-dim and 89-dim SVM have **identical** Macro-F1 (0.1843) — the extra 11 dims (F0/RMS/ZCR/Pause) contribute nothing at this stage.
- Against the true floor (0.0880), SVM's 0.1843 is **2.1×**: the traditional pipeline carries real but weak signal rather than sitting below a majority-class baseline.
- RF has the highest raw Accuracy (45.5%), but its Macro-F1 (0.1320) is only **+0.044 above the always-neutral floor** (0.0880) while leaving 4 of 7 classes at zero recall — see per-class breakdown below.
- All Macro-F1 values are far below emotion2vec+ paper numbers (~62% after fine-tuning), reflecting the speaker-independent + zero-shot + 7-class fine-grained combination.

## 5. Per-Class F1 (test set)

| Class | P1 (78d SVM) | P2 (89d SVM) | P3 (RF) | P4 (emotion2vec+) | Always-Neutral |
|---|---:|---:|---:|---:|---:|
| happy | 0.151 | 0.161 | **0.000** | 0.218 | 0.000 |
| sad | 0.169 | 0.166 | 0.036 | 0.157 | 0.000 |
| angry | 0.346 | 0.333 | 0.272 | **0.391** | 0.000 |
| neutral | 0.210 | 0.226 | **0.615** | 0.458 | 0.616 |
| surprised | 0.268 | 0.269 | **0.000** | 0.117 | 0.000 |
| disgusted | 0.029 | 0.029 | **0.000** | 0.034 | 0.000 |
| fearful | 0.116 | 0.105 | **0.000** | 0.036 | 0.000 |
| **Macro** | **0.184** | **0.184** | **0.132** | **0.202** | **0.088** |

## 6. Analysis

### SVM (P1 / P2)

Both SVMs chose C=1.0 on val. The `class_weight='balanced'` setting produces per-class weights ranging from ~0.35 (neutral) to ~2.67 (fearful), strongly penalizing misclassification of minority classes. Consequences:

- neutral recall is extremely low (P1/P2: ~14–15% of true neutral samples are correctly identified — the SVM actively avoids predicting neutral)
- angry and surprised get the most weight and show the strongest F1
- disgusted is nearly undetectable (F1 ~0.03), likely because its acoustic cues overlap heavily with angry

The 11 extra dimensions (F0/RMS/ZCR/Pause) in P2 give zero Macro-F1 improvement over P1, suggesting those features either carry speaker-dependent noise or are not discriminative at all at this scale.

### RandomForest (P3)

RF selected n_estimators=200 on val. Despite the highest raw Accuracy (45.5%), its Macro-F1 (0.132) clears the always-neutral floor (0.088) by only +0.044 while its Accuracy is +1.0 pp above the majority-class rate (44.5%). The root cause: **zero recall on 4 of 7 classes**. The model degenerates into predicting neutral for almost everything — neutral recall is 0.94, while happy/surprised/disgusted/fearful all have recall = 0. The Macro-F1 headroom therefore comes from a single non-neutral class (angry), not from usable multi-class behaviour.

The `class_weight='balanced_subsample'` strategy, which rebalances every bootstrap sample, is ineffective here because the train/test speaker disjunction breaks the tree-split assumptions. Tree nodes learn speaker-specific rather than emotion-specific thresholds.

### emotion2vec+ Zero-Shot (P4)

Best Macro-F1 at 0.202. The 7-level hierarchy is resolved by prompt-engineering class embeddings; no gradient update is performed. Limitations:

- 16 samples rejected (coverage 99.2%) because the 9-level emotion2vec taxonomy could not be cleanly mapped to our 7 EmotionTalk labels; they are counted as errors in full-set Accuracy (32.35% vs 32.62% accepted-only)
- Performance gap vs. published fine-tuned numbers (~62%) is expected: zero-shot, speaker-independent, and 7-way fine-grained classification is fundamentally harder
- angry and neutral are the strongest classes (F1 0.39 / 0.46); fearful is the weakest (0.04)

## 7. Known Issues Carried Forward

1. **Neutral imbalance (44.5% test)** — SVM's `class_weight='balanced'` over-penalizes neutral prediction; RF degenerates to majority-class memorization. Both directions are being investigated separately (see ablation report + TBD follow-up experiments).
2. **11 extra dims contribute zero (P1 = P2)** — the ablation report confirms RMS+Pause actively hurt SVM and F0 was neutral to both classifiers.
3. **RF is effectively unusable** — Macro-F1 is only +0.044 above the always-neutral floor (0.0880), Accuracy is +1.0 pp over the majority-class rate, and 4 of 7 classes have zero recall. To be dropped from the traditional pipeline unless speaker-aware sampling is introduced.
4. **Val/test share speakers 02 and 13** — this is by dataset design, not a split leakage bug, but means val/test are not fully independent.
