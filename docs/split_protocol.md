# Frozen Split Protocol

> Owner: B | Version: `official_9to1_v1` | Status: frozen, shared with A/C
> Issue: [#10](https://github.com/uo10/ASR-EmoVoice/issues/10) (B1-04)

## 1. Main protocol

All reported acoustic and fusion results use `official_9to1`: the official
EmotionTalk G-group release split exported verbatim, matching the paper
(Table 7).

| Split | Samples | Speakers | Source |
|---|---:|---:|---|
| train | 15,413 | 13 | official train (05–19 except 13, 15) |
| val | 1,908 | 4 | official val (01, 02, 13, 15) |
| test | 1,929 | 4 | official test (02, 13, 20, 21) |

Cross-split speaker overlap:

| Pair | Shared speakers |
|---|---|
| `train_val` | none |
| `train_test` | none |
| `val_test` | **02, 13** (793 of 1,929 test rows, 41.1%) |

### Why the official split is the main protocol

1. It matches the paper's release split, so acoustic numbers are directly
   comparable with published EmotionTalk results.
2. The text branch (`experiments/evaluate_text.py`) reads the original `split`
   column from `metadata.csv`, so acoustic and text predictions already share
   this mapping.
3. Train is speaker-disjoint from both val and test, so the **test** numbers
   are not contaminated by speaker leakage.

`random_9to1` (17,321 / 1,929, 19 shared speakers) remains an upper-bound
reference only and must not be reported next to the main protocol.

## 2. How val may be used

`val` shares speakers 02 and 13 with `test`. Both speakers contribute 793 of
the 1,929 test rows, so parameters selected on `val` can be optimistic for
those speakers.

Therefore:

- `val` is for **early stopping and coarse selection only** (learning rate,
  epoch count, rejection thresholds, static fusion weight).
- Final numbers are reported on `test` **once**, using the parameters chosen
  on `val`.
- Reports must state that `val` and `test` share speakers 02 and 13, and must
  not claim that all three splits are speaker-disjoint.

## 3. Files and hashes

Generated files live under `experiments/results/redivide/splits/` and are
**not committed** (the repository ignores sample-level artifacts). Transfer
them out of band and verify the hash before use.

| File | SHA-256 |
|---|---|
| `official_9to1.csv` (train/val/test) | `4c2cf733b2704fd8c88389f06f10931a289dafa55dcf842605c3a3ce6f61b662` |
| `official_9to1_manifest.json` | contains the hash above, counts, class support, overlaps |
| `strict_9to1.csv` (train/test, no val) | `8ecc6f19cdabd26e52972ee34c450906befb6605a5c32f85d857021aa0610fa3` |

`strict_9to1.csv` is the official train/test pair with `val` folded back into
train. It stays for scripts that only understand `train`/`test`; its numbers
equal `official_9to1` on the test set.

## 4. How to consume it

- Join on `sample_id`; `split` is one of `train`, `val`, `test`.
- `experiments/evaluate_ser.py` reads `data/processed/features.npz`;
  `experiments/evaluate_text.py` reads `data/processed/metadata.csv`. The
  generator verifies both files have identical `sample_id` sets and agree on
  `emotion`, `speaker_id` and the official split before writing the frozen CSV.
- `experiments/evaluate_fusion.py` joins acoustic and text prediction CSVs on
  `sample_id`; run `--select` on `val` and evaluate variants on `test`.
- Tune thresholds and static fusion weights on `val` only; evaluate `test` once.

## 5. Regenerate and verify

```console
python scripts/redivide_splits.py
```

The script rewrites the CSVs, the manifest and `split_summary.json`. It fails
loudly when `metadata.csv` and `features.npz` disagree, and prints the
per-split speaker overlap. To verify a received copy:

```console
python -c "import hashlib;print(hashlib.sha256(open('official_9to1.csv','rb').read()).hexdigest())"
```

## 6. Known limitations

- `val` and `test` share speakers 02 and 13 (793 of 1,929 test rows). Anything
  selected on `val` should be treated as slightly optimistic for test; this is
  the paper's own split and is standard practice, but it must be stated.
- The official val block is used by the main protocol, so results must state
  that `official_9to1` is the protocol and that `val`/`test` share speakers.
