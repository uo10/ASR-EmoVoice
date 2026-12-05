"""批量提取 89 维声学特征。Owner: B。

输入:  data/processed/metadata.csv
输出:  data/processed/features.npz
        X (N, 89) float32 + sample_id/audio_path/emotion/speaker_id/split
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
    parser = argparse.ArgumentParser(description="批量提取 89 维声学特征")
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
    print(f"待处理: {len(rows)} 条", flush=True)

    kept: list[dict[str, str]] = []
    features = np.zeros((len(rows), FEATURE_DIM), dtype=np.float32)
    failures: list[tuple[str, str]] = []
    start = time.time()

    for index, row in enumerate(rows, 1):
        try:
            vector = extract_features(preprocess(row["audio_path"]))
        except Exception as exc:  # 记录坏样本，不中断整批
            failures.append((row["sample_id"], str(exc)))
        else:
            features[len(kept)] = vector.astype(np.float32)
            kept.append(row)

        if index % 1000 == 0:
            elapsed = time.time() - start
            rate = index / elapsed
            eta = (len(rows) - index) / rate
            print(
                f"  {index}/{len(rows)} | {rate:.1f} 条/s | 预计剩余 {eta / 60:.1f} 分钟",
                flush=True,
            )

    features = features[: len(kept)]
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        X=features,
        sample_id=np.array([r["sample_id"] for r in kept]),
        audio_path=np.array([r["audio_path"] for r in kept]),
        emotion=np.array([r["emotion"] for r in kept]),
        speaker_id=np.array([r["speaker_id"] for r in kept]),
        split=np.array([r["split"] for r in kept]),
    )

    if failures:
        fail_path = target.with_name("features_failed.csv")
        with fail_path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sample_id", "error"])
            writer.writerows(failures)
        print(f"\n失败 {len(failures)} 条，已写入 {fail_path}", flush=True)

    elapsed = time.time() - start
    print(f"\n完成: {len(kept)}/{len(rows)} 条，用时 {elapsed / 60:.1f} 分钟", flush=True)
    print(f"特征矩阵: {features.shape} -> {target}", flush=True)

    if failures:
        raise SystemExit(f"存在 {len(failures)} 条失败样本，请检查 {fail_path}")


if __name__ == "__main__":
    main()
