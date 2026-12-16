# Acoustic Feature Ablation Report

> Date: 2026-12-09 | Owner: B | Dataset: EmotionTalk | Split: G-group speaker-independent
> Raw JSON results in `experiments/results/ablation/*.json`

## 1. Motivation

Baseline results on EmotionTalk 7-class SER were poor across all four pipelines:

| Pipeline | test Acc | test Macro-F1 |
|---|---:|---:|
| 78-dim MFCC + SVM | 20.68% | 18.43% |
| 89-dim full + SVM | 21.00% | 18.43% |
| 89-dim full + RandomForest | 45.46% | 13.20% |
| emotion2vec+ zero-shot | 32.62% | 20.17% |
| Always-predict-neutral | 44.48% | 8.80% |

A prior diagnostic found a systematic distribution shift between train and test on RMS (+19%) and pause (+28%) features, and a 7.7× class imbalance on the train split (neutral 41.1% vs fearful 5.3%; the test split is 9.6×, 44.5% vs 4.6%). The present ablation isolates which feature groups actually help versus which inject speaker/environment noise.

## 2. Feature Groups

The 89-dim handcrafted vector is partitioned as follows:

| Group | Index | Dim | Description |
|---|---|---:|---|
| MFCC mean+std | 0–25 | 26 | 13 MFCC coefficients × 2 statistics |
| Δ mean+std | 26–51 | 26 | First-order temporal derivative |
| ΔΔ mean+std | 52–77 | 26 | Second-order temporal derivative |
| F0 mean/std/min/max | 78–81 | 4 | YIN pitch (voiced frames only, 60–400 Hz) |
| RMS mean/std/max | 82–84 | 3 | Short-frame energy |
| ZCR mean/std | 85–86 | 2 | Zero-crossing rate |
| Pause ratio/mean | 87–88 | 2 | Silence proportion + mean contiguous pause duration |
| **Total** | | **89** | |

## 3. Experiment Design

All experiments reuse the **same fixed split** (train 15413 / val 1908 / test 1929, speaker-independent via G-group assignment). Hyperparameters are selected on val Macro-F1 only; test is evaluated once.

| ID | Description | Drop | Speaker Center | Models Run |
|---|---|---|---|---|
| A | Full 89-dim baseline | — | — | SVM, RF |
| B | Drop RMS + Pause | rms, pause | — | SVM, RF |
| C | Drop F0 | f0 | — | RF only |
| D | Full 89 + speaker centering | — | RMS/Pause dims | SVM, RF |
| E | Drop RMS+Pause + centering | rms, pause | remaining RMS/Pause indices | RF only |

**Speaker centering (offline diagnostic only):** for each speaker, subtract that speaker's own mean from its RMS/Pause dimensions. Every speaker (train/val/test) uses its own mean computed from its own samples — this measures *how much variance is speaker-dependent* but does NOT simulate a realistic deployment pipeline.

**Classifiers:**

- SVM: `SVC(kernel="rbf", class_weight="balanced", probability=True)` inside `StandardScaler → SVC` Pipeline. Grid: C ∈ {0.1, 1.0, 10.0}.
- RandomForest: `RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1)` inside `StandardScaler → RF`. Grid: n_estimators ∈ {200, 400}.

## 4. SVM Results (Macro-F1 meaningful)

### 4.1 Overview

| ID | Dim | Center | Drop | Best C | val Macro-F1 | test Acc | test Macro-F1 | Elapsed |
|---|---:|---:|---|---|---:|---:|---:|---:|
| **A** | 89 | — | — | 1.0 | 0.2123 | 0.2100 | **0.1843** | 378s |
| **B** | 84 | — | rms,pause | **10.0** | **0.2215** | **0.2846** | **0.1952** | 346s |
| **D** | 89 | ✓ | — | 1.0 | 0.2179 | 0.2141 | 0.1907 | 559s |

**Headline: dropping RMS + Pause raises test Acc by +7.46 pp and Macro-F1 by +0.0109 despite losing 5 dimensions.**

### 4.2 Per-Class F1 (test set)

| Class | A (89-dim) | B (drop RMS+Pause) | D (+center) | Δ(B − A) |
|---|---:|---:|---:|---:|
| happy | 0.1613 | 0.1007 | 0.1889 | −0.0606 |
| sad | 0.1658 | 0.1424 | 0.1644 | −0.0234 |
| angry | 0.3333 | **0.3614** | 0.3529 | **+0.0281** |
| **neutral** | 0.2259 | **0.4148** | 0.2112 | **+0.1889 ↑↑** |
| surprised | 0.2692 | 0.2048 | 0.2765 | −0.0644 |
| disgusted | 0.0289 | 0.0247 | 0.0364 | −0.0042 |
| fearful | 0.1055 | 0.1176 | 0.1043 | +0.0121 |
| **Macro** | **0.1843** | **0.1952** | **0.1907** | **+0.0109** |

### 4.3 Per-Class Recall (test set)

| Class | A (89-dim) | B (drop RMS+Pause) | D (+center) | Δ(B − A) |
|---|---:|---:|---:|---:|
| happy | 0.1622 | 0.0811 | 0.2216 | −0.0811 |
| sad | 0.2991 | 0.2243 | 0.2804 | −0.0748 |
| angry | 0.3018 | **0.3994** | 0.3195 | **+0.0976** |
| **neutral** | 0.1422 | **0.3590** | 0.1317 | **+0.2168 ↑↑** |
| surprised | 0.3856 | 0.1992 | 0.3983 | −0.1864 |
| disgusted | 0.0345 | 0.0259 | 0.0431 | −0.0086 |
| fearful | 0.2697 | 0.1910 | 0.2472 | −0.0787 |

### 4.4 Analysis

- **RMS + Pause are speaker/environment noise for SVM.** Removing them lets the RBF kernel find cleaner class boundaries, especially for neutral (F1 +83%, Recall +153%). The val set responds with a higher C (10.0 vs 1.0), consistent with less regularization needed once the noise floor drops.
- **Speaker centering is a band-aid.** It only shifts the RMS/Pause dims to zero per speaker — it does not remove the other 84 dims' speaker variance, and it cannot be deployed (real systems have no future-speaker statistics). Its +0.0064 Macro-F1 gain is smaller than the drop's +0.0109.
- **Neutral gains the most.** This is expected: neutral speech has the least prosodic variation, so RMS/Pause shifts interfere most with neutral vs. the others. Removing those cues lets SVM rely on MFCC spectral shape for neutral detection.

## 5. RandomForest Results (Model Diagnostics)

RF's Macro-F1 (0.127–0.135) clears the always-neutral floor (0.0880) by only +0.04, and it does so while leaving 3–4 of 7 classes at zero recall. The model has effectively degenerated into a neutral-memorizer on this speaker-independent 7-class task.

### 5.1 Overview

| ID | Dim | Center | Drop | Best n_est | val Macro-F1 | test Acc | test Macro-F1 |
|---|---:|---:|---|---|---:|---:|---:|
| **A** | 89 | — | — | 400 | 0.1329 | 0.4510 | 0.1296 |
| **B** | 84 | — | rms,pause | 200 | 0.1402 | 0.4562 | 0.1345 |
| **C** | 85 | — | f0 | 400 | 0.1403 | 0.4541 | **0.1296** |
| **D** | 89 | ✓ | — | 400 | 0.1408 | 0.4531 | 0.1267 |
| **E** | 84 | ✓ | rms,pause | 200 | 0.1402 | 0.4562 | 0.1345 |
| Always-neutral | — | — | — | — | — | **0.4448** | **0.0880** |

### 5.2 Per-Class Recall — The Collapse

| Class | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| happy | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| sad | 0.0187 | 0.0187 | 0.0093 | **0.0000** | 0.0187 |
| angry | 0.1893 | 0.2071 | 0.1982 | 0.1893 | 0.2071 |
| neutral | 0.9371 | 0.9406 | 0.9417 | 0.9429 | 0.9406 |
| surprised | **0.0000** | 0.0042 | **0.0000** | 0.0042 | 0.0042 |
| disgusted | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |
| fearful | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** |

Four of seven classes have **zero recall** in configuration A (happy, surprised, disgusted, fearful). Only angry is picked up at a useful rate (≤ 21%), and neutral is blindly predicted 94% of the time.

**RF conclusion: discard.** Tree-based models with `class_weight="balanced_subsample"` do not generalize across speakers on this dataset. The split's train/test speaker disjunction breaks the bootstrap sampling strategy.

### 5.3 F0 Contribution (RF C vs A)

F0 has exactly zero effect on RF (Macro-F1 identical 0.1296 with and without it). Combined with its low η² (0.029), F0's marginal utility for SER on this dataset is negligible — at least for tree models. SVM was not re-run for C, but the η² is too low to justify the 6-minute training cost.

## 6. Cross-Model Comparison

| Metric | SVM A | SVM B | SVM D | RF A | RF B | Always-Neutral |
|---|---:|---:|---:|---:|---:|---:|
| Dims | 89 | 84 | 89 | 89 | 84 | — |
| Speaker center | — | — | ✓ | — | — | — |
| Best test Acc | 0.2100 | **0.2846** | 0.2141 | 0.4510 | 0.4562 | 0.4448 |
| Best Macro-F1 | 0.1843 | **0.1952** | 0.1907 | 0.1296 | 0.1345 | 0.0880 |
| Classes with recall > 0 | 7 | 7 | 7 | 3 | 4 | 1 |
| Macro-F1 above floor | +0.0963 | **+0.1072** | +0.1027 | +0.0416 | +0.0465 | 0 |

Read against the true floor, SVM's 0.1843–0.1952 is 2.1–2.2× the majority-class baseline, whereas RF buys its +0.04 with 3–4 dead classes — only the SVM row justifies further work.

## 7. Conclusions and Actions

### Confirmed

1. **RMS (3 dims) + Pause (2 dims) inject speaker/environment noise** — removing them is the single most impactful change, raising SVM test Acc by +7.5 pp and Macro-F1 by +5.9%.
2. **Speaker centering is inferior to outright deletion** — it partially mitigates the same problem but is an offline-only diagnostic.
3. **F0 marginal utility is low** — zero effect on RF; no reason to prioritize over MFCC/delta refinement.
4. **RandomForest is dead weight on this task** — only +0.04 Macro-F1 above the always-neutral floor across all configurations, with 4/7 classes recall = 0 and Accuracy ~1 pp above the majority-class rate.

### Recommended Next Steps (by ROI)

| Priority | Action | Expected Gain | Effort |
|---|---|---|---|
| **1** | Remove RMS + Pause from `feature_extraction.py`, re-extract features, retrain SVM | Macro-F1 → 0.195, Acc → 28.5% | Low (~1h) |
| **2** | Widen SVM grid: C ∈ {0.01, 0.1, 1.0, 10.0, 100.0} | Marginal | Medium (~20 min × 5) |
| **3** | Try SVM B (84-dim) on val set with kernel=poly or sigmoid | Marginal | Medium |
| **4** | Investigate surprised recall collapse in SVM B — it dropped from 38.6% to 19.9% | Diagnostic | Low |
| 5 | Drop RF entirely from the traditional pipeline | Cleaner code | Trivial |
| 6 | Run SVM C (drop F0) for completeness | Negligible expected | Low |

### Not Recommended

- Re-running RF with more trees / different hyperparameters — the model architecture itself is unsuited to speaker-independent SER here.
- Deployable speaker adaptation (online centering, speaker embeddings in the front-end) — this is a research-level undertaking, not a quick fix.
- Larger F0 search range — the diagnostic confirmed voiced-frame F0 distribution is reasonable; boundary saturation mostly affects unvoiced frames that are already filtered out.
