"""Build the two 9:1 re-split protocols and archive them. Owner: B.

Protocols
    random  : stratified 9:1 by emotion, speakers may cross the split
              (matches the EmotionTalk paper protocol; upper bound).
    strict  : the existing G-group speaker-disjoint split, with val dropped
              (train 15413 / test 1929, no shared speaker between train/test).

Outputs
    experiments/results/redivide/splits/random_9to1.csv
    experiments/results/redivide/splits/strict_9to1.csv
    experiments/results/redivide/splits/split_summary.json

Usage
    python scripts/redivide_splits.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.model_selection import train_test_split

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
SEED = 42
TEST_SIZE = 1929


def save_split(name: str, sample_ids, emotions, speakers, assignment) -> dict:
    keep = np.asarray(assignment) != ""
    sample_ids = np.asarray(sample_ids)[keep]
    emotions = np.asarray(emotions)[keep]
    speakers = np.asarray(speakers)[keep]
    assignment = np.asarray(assignment)[keep]

    path = OUT_DIR / f"{name}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "emotion", "speaker_id", "split"])
        for sid, emo, spk, part in zip(sample_ids, emotions, speakers, assignment):
            writer.writerow([sid, emo, spk, part])

    train_emotions = Counter(emotions[assignment == "train"])
    test_emotions = Counter(emotions[assignment == "test"])
    train_speakers = set(speakers[assignment == "train"])
    test_speakers = set(speakers[assignment == "test"])
    shared = sorted(train_speakers & test_speakers)
    summary = {
        "protocol": name,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "train": int((assignment == "train").sum()),
        "test": int((assignment == "test").sum()),
        "train_speakers": len(train_speakers),
        "test_speakers": len(test_speakers),
        "shared_speakers": shared,
        "train_class_counts": {label: int(train_emotions.get(label, 0)) for label in DATASET_LABELS},
        "test_class_counts": {label: int(test_emotions.get(label, 0)) for label in DATASET_LABELS},
    }
    for part in ("train", "test"):
        counts = summary[f"{part}_class_counts"]
        total = summary[part]
        summary[f"{part}_class_ratio"] = {
            label: round(count / total, 4) for label, count in counts.items()
        }
    print(
        f"[{name}] train {summary['train']} / test {summary['test']} | "
        f"shared speakers: {shared or 'none'}",
        flush=True,
    )
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    sample_ids = data["sample_id"].astype(str)
    emotions = data["emotion"].astype(str)
    speakers = data["speaker_id"].astype(str)
    origin = data["split"].astype(str)

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample_id in features.npz")

    # --- strict: reuse the official G-group split, drop val ---
    strict = np.where(origin == "train", "train", np.where(origin == "test", "test", ""))
    strict_summary = save_split("strict_9to1", sample_ids, emotions, speakers, strict)

    # --- random: stratified 9:1 over the whole dataset ---
    indices = np.arange(len(sample_ids))
    train_idx, test_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=SEED, stratify=emotions
    )
    random_assignment = np.array(["",] * len(indices), dtype=object)
    random_assignment[train_idx] = "train"
    random_assignment[test_idx] = "test"
    random_summary = save_split("random_9to1", sample_ids, emotions, speakers, random_assignment)

    summary = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "strict": strict_summary,
        "random": random_summary,
    }
    (OUT_DIR / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nsaved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
