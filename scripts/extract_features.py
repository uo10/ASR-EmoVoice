"""Batch extraction of the 89-dimensional acoustic features. Owner: B.

Input:  data/processed/metadata.csv
Output: data/processed/features.npz
        X (N, 89) float32 plus sample_id/audio_path/emotion/speaker_id/split
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.feature_extraction import FEATURE_DIM, extract_features
from audio.preprocessing import preprocess


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-extract the 89-dimensional acoustic features"
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=PROJECT_ROOT / "data/processed/metadata.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/processed/features.npz",
    )
    args = parser.parse_args()

    with args.metadata.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"rows to process: {len(rows)}", flush=True)

    kept: list[dict[str, str]] = []
    features = np.zeros((len(rows), FEATURE_DIM), dtype=np.float32)
    failures: list[tuple[str, str]] = []
    start = time.time()

    for index, row in enumerate(rows, 1):
        try:
            vector = extract_features(preprocess(row["audio_path"]))
        except Exception as exc:  # record bad samples without aborting the batch
            failures.append((row["sample_id"], str(exc)))
        else:
            features[len(kept)] = vector.astype(np.float32)
            kept.append(row)

        if index % 1000 == 0:
            elapsed = time.time() - start
            rate = index / elapsed
            eta = (len(rows) - index) / rate
            print(
                f"  {index}/{len(rows)} | {rate:.1f} rows/s | "
                f"eta {eta / 60:.1f} min",
                flush=True,
            )

    features = features[: len(kept)]
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        X=features,
        sample_id=np.array([row["sample_id"] for row in kept]),
        audio_path=np.array([row["audio_path"] for row in kept]),
        emotion=np.array([row["emotion"] for row in kept]),
        speaker_id=np.array([row["speaker_id"] for row in kept]),
        split=np.array([row["split"] for row in kept]),
    )

    if failures:
        fail_path = target.with_name("features_failed.csv")
        with fail_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sample_id", "error"])
            writer.writerows(failures)
        print(f"\n{len(failures)} failures written to {fail_path}", flush=True)

    elapsed = time.time() - start
    print(
        f"\ndone: {len(kept)}/{len(rows)} rows in {elapsed / 60:.1f} min",
        flush=True,
    )
    print(f"feature matrix: {features.shape} -> {target}", flush=True)

    if failures:
        raise SystemExit(
            f"{len(failures)} samples failed; see {fail_path}"
        )


if __name__ == "__main__":
    main()
