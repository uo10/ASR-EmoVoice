# Frozen Split Protocol

> Owner: B | Version: `strict_9to1_v1` | Status: frozen, shared with A/C
> Issue: [#10](https://github.com/uo10/ASR-EmoVoice/issues/10) (B1-04)

## 1. Main protocol

All reported acoustic and fusion results use `strict_9to1_val`: the official
EmotionTalk G-group speaker-disjoint split, with a validation block carved out
of the official train block.

| Split | Samples | Speakers | Source |
|---|---:|---:|---|
| train | 13,665 | 12 | official train minus val speakers |
| val | 1,748 | 1 | speaker `11`, selected from official train |
| test | 1,929 | 4 | official G-group test |

Speaker overlap between every pair of splits is empty (`train_val`,
`train_test`, `val_test`).

### Why this variant exists

The legacy `strict_9to1` protocol kept only train/test and dropped validation,
so thresholds and static fusion weights had nowhere to be tuned. This variant
adds a validation block that is speaker-disjoint from both train and test.

The official val block (1,908 samples) is **not** used: `docs/baseline_results.md`
already records that it shares speakers 02 and 13 with test, which would leak
speaker information into threshold selection.

`random_9to1` (17,321 / 1,929, 19 shared speakers) remains an upper-bound
reference only and must not be reported next to the main protocol.

## 2. Validation rule

1. Candidate speakers are the 13 speakers of the official train block.
2. Speakers are ranked by `sha256("emovoice-strict9to1-v1:" + speaker_id)`.
3. Speakers are added in that order until the validation block reaches 10% of
   the official train size (1,748 / 15,413 = 11.3% here) and all seven labels
   are present. The first ranked speaker already satisfies both conditions.
4. Test speakers are never candidates, so the three splits stay disjoint.

## 3. Files and hashes

Generated files live under `experiments/results/redivide/splits/` and are
**not committed** (the repository ignores sample-level artifacts). Transfer
them out of band and verify the hash before use.

| File | SHA-256 |
|---|---|
| `strict_9to1_val.csv` (train/val/test) | `a83dbfe7869e5365122186dde5499f7364cdb6ef5fdb856a428dab78cada19b8` |
| `strict_9to1.csv` (legacy train/test) | `8ecc6f19cdabd26e52972ee34c450906befb6605a5c32f85d857021aa0610fa3` |
| `strict_9to1_val_manifest.json` | contains both hashes, counts, class support |

`strict_9to1.csv` is kept unchanged for scripts that only understand train/test.
It is exactly the frozen protocol with the validation rows folded back into
train.

## 4. How to consume it

- Join on `sample_id`; `split` is one of `train`, `val`, `test`.
- `experiments/evaluate_ser.py` reads `data/processed/features.npz`;
  `experiments/evaluate_text.py` reads `data/processed/metadata.csv`. The
  generator verifies both files have identical `sample_id` sets and agree on
  `emotion`, `speaker_id` and the official split before writing the frozen CSV.
- `evaluate_text.py` must join `metadata.csv` to `strict_9to1_val.csv` instead
  of trusting the original `split` column.
- Tune thresholds and static fusion weights on `val` only; evaluate `test` once.

## 5. Regenerate and verify

```console
python scripts/redivide_splits.py
```

The script rewrites the CSVs, the manifest and `split_summary.json`. It fails
loudly when `metadata.csv` and `features.npz` disagree, and prints the
per-split speaker overlap. To verify a received copy:

```console
python -c "import hashlib;print(hashlib.sha256(open('strict_9to1_val.csv','rb').read()).hexdigest())"
```

## 6. Known limitations

- The validation block is a single speaker (1,748 samples). It is speaker-
  disjoint but narrower than a multi-speaker validation set; threshold choices
  should be re-checked on `train` cross-validation if they look unstable.
- The official val block remains unused by design; results must state that
  `strict_9to1_val` is the protocol, not the paper's original val split.
