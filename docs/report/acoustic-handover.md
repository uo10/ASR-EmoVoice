# Acoustic Branch Handover

> Owner: B | Issue: #11 (B3-04) | Protocol: `strict_9to1_v2`
> This note lists the delivered artifacts, loading commands, evidence and known
> constraints. Weights, audio and prediction files are not tracked in Git.

## 1. Selected backend

| Role | Backend | Why |
| --- | --- | --- |
| Primary (report) | HuBERT Base (frozen) + SVM | Best strict Macro-F1 (0.2110) and UA (0.2551) |
| Demo alternative | emotion2vec+ zero-shot | Best accuracy (32.62%) and the only native rejection path |
| CPU fallback | MFCC 78-d + SVM | 10.5 MB, CPU-only, no Transformer |

`core/pipeline.py` defaults to the HuBERT branch since PR #14 (A3). The
traditional entry remains callable and is used by `experiments/evaluate_ser.py`
and as a fallback when the HuBERT artifacts are absent.

## 2. Artifacts

| Path | Size | Provenance / regeneration |
| --- | ---: | --- |
| `models/hubert_base_ls960/` | 360.0 MB | `facebook/hubert-base-ls960` (`config.json`, `model.safetensors`) |
| `models/acoustic_hubert_svm.joblib` | 90.3 MB | `python scripts/export_hubert_svm.py` (strict train, 15,413 utterances) |
| `models/acoustic_mfcc_svm.joblib` | 10.5 MB | `python acoustic/train.py` (78-d slice) |
| `models/acoustic_full_svm.joblib` | 11.8 MB | `python acoustic/train.py` (89-d) |
| `models/acoustic_full_rf.joblib` | 204.8 MB | `python acoustic/train.py` (diagnostic baseline) |
| `models/emotion2vec_plus_large/` | 1.86 GB | FunASR model zoo / ModelScope; zero-shot, stored whole |
| `models/emotion2vec_finetuned.pt` | 96.1 MB | negative control only, not for delivery |

No model file, audio file, prediction CSV or secret is committed. Transfer the
weights out of band (network drive) and keep the directory names unchanged:
`acoustic/hubert_ser.py` resolves the encoder at `models/hubert_base_ls960` and
the classifier at `models/acoustic_hubert_svm.joblib`.

## 3. Environment

Verified in the development environment (`D:\Anaconda\envs\emvoice`):

```
scikit-learn 1.7.2
torch 2.14.1+cu126
transformers 5.20.2
numpy 2.2.6
scipy 1.15.3
librosa 0.11.0
soundfile 0.14.0
```

`scikit-learn` must match on the loading side: joblib unpickling across minor
versions is not guaranteed.

## 4. Loading commands

```python
from audio.preprocessing import preprocess

# primary backend (GPU recommended)
from acoustic.hubert_ser import predict_acoustic as predict_hubert
result = predict_hubert(preprocess("clip.wav"))

# CPU fallback
from acoustic.traditional_ser import predict_acoustic as predict_svm
result = predict_svm(preprocess("clip.wav"), model="mfcc_svm")

# zero-shot backend (funasr + GPU)
from acoustic.pretrained_ser import predict_acoustic as predict_zero_shot
result = predict_zero_shot(preprocess("clip.wav"))
```

CLI smoke (one real audio file):

```bash
python -m acoustic.visualization --audio data/raw/EmotionTalk/G00001_02_01_002.wav --out /tmp/payload.json
```

The visualization payload is contract `acoustic-viz-v1`; see
`docs/report/acoustic-visualization-contract.md`.

## 5. Evidence

- Strict metrics (accepted / full-set / per-class support / 7x7 confusion) are
  recomputed from the archived prediction CSVs by
  `python experiments/refresh_metrics.py --protocol strict_9to1`.
- Tests: full suite `python -m pytest -q tests` -> 417 passed, 5 skipped in
  60.7 s on the merged branch; `python -m compileall -q core audio acoustic
  semantic fusion interaction experiments tests` -> OK. Targeted suites:
  `tests/test_refresh_metrics.py` (3), `tests/test_visualization.py` (7),
  `tests/test_audio_features.py` (9), `tests/test_acoustic_models.py` (10),
  `tests/test_hubert_ser.py` (7 + 1 skipped real smoke).
- Real smokes executed locally:
  - traditional bundle on a real utterance: 5.8 s including library warm-up;
  - HuBERT CPU forward on a real utterance: 71.3 s including 360 MB model load;
  - visualization payload: 3.58 s audio -> 1,470 waveform points, 300 MFCC
    frames, 76,981 bytes.
- Cross-machine smoke: **pending**. Run the CLI above on a second machine with
  the same dependency versions and record wall time and output label.

## 6. Reproduction

```bash
python scripts/redivide_traditional.py --protocol strict_9to1
python scripts/redivide_hubert.py --protocol strict_9to1
python scripts/redivide_zeroshot.py --protocol strict_9to1
python scripts/export_hubert_svm.py
python experiments/refresh_metrics.py --protocol strict_9to1
python -m pytest -q tests
```

Approximate cost: handcrafted SVM/RF about one minute per configuration on CPU;
HuBERT feature extraction 8.6 min on GPU plus 3 min SVM fit; fine-tuned
controls about 1-1.5 GPU hours each and are not needed to reproduce the
delivered numbers.

## 7. Handoff to other owners

For fusion (A):

- 14-column prediction CSVs:
  `experiments/results/redivide/{traditional,hubert,zeroshot,finetune,hubert_finetune}/strict_9to1/*_predictions.csv`
- Aggregated metrics:
  `experiments/results/redivide/metrics_summary_strict_9to1.json`
- Frozen mapping and SHA-256:
  `experiments/results/redivide/splits/strict_9to1_manifest.json`
  (`strict_9to1.csv` hash `4c2cf733...`, 1,929 test rows).

For the client (C):

- Chart data: `acoustic.visualization.chart_payload(audio, result)`, JSON only,
  bounded to 1,500 waveform points and 300 frames; 3.6 s audio is about 77 KB.
- Distribution fields: seven probabilities in canonical order, `null` when the
  result is rejected (`available=False`).
- Integration record: one joint run with the Electron client is still pending
  and must be appended to the contract document.

## 8. Known constraints

- **Validation overlap.** Official `val` shares speakers 02 and 13 with `test`
  (793 of 1,929 rows). Hyper-parameters chosen on `val` are mildly optimistic;
  test is reported once.
- **Scores are not calibrated.** The HuBERT bundle uses
  `softmax(decision_function)`; entropy weighting is fine, calibrated-confidence
  claims are not.
- **Accuracy is low.** HuBERT + SVM is 24.73% accuracy; it wins on Macro-F1 and
  UA, not on per-utterance hit rate. Fusion should keep the text branch dominant.
- **No rejection in HuBERT/traditional backends.** Only emotion2vec+ has native
  out-of-taxonomy mass; `quality=1.0` is a placeholder, not a confidence.
- **CPU latency.** A HuBERT forward costs about one minute on CPU for a short
  utterance; the desktop demo needs a GPU.

## 9. Deferred (P1, registered)

Status: intentionally not implemented in this issue; to be tracked as P1
follow-ups in issue #11.

- **B2-03 input quality score** in `[0, 1]` for empty / short / near-silent
  inputs, with reproducible noise generation and SNR tolerance notes.
- **B3-02 noise robustness** (clean / 0 / 10 / 20 dB); feature ablation is
  already reported in `docs/ablation_report.md`.
