"""Build the re-split protocols, freeze the main one, and archive them. Owner: B.

Protocols
    random  : stratified 9:1 by emotion, speakers may cross the split
              (relaxed upper bound; the official val block is folded into train).
    strict  : the existing G-group speaker-disjoint split, with val dropped
              (train 15413 / test 1929, no shared speaker between train/test).
              Its sizes 15413 / 1908 / 1929 match the official EmotionTalk
              release split (paper Table 7), so this is the paper-comparable one.
    strict_9to1_val : the frozen main protocol. Same train/test as strict, but a
              speaker-disjoint validation block is carved out of the official
              train block so threshold and weight search never touch test.
              The official val block stays unused because its speakers also
              appear in test (see docs/split_protocol.md).

Outputs
    experiments/results/redivide/splits/random_9to1.csv
    experiments/results/redivide/splits/strict_9to1.csv
    experiments/results/redivide/splits/strict_9to1_val.csv
    experiments/results/redivide/splits/strict_9to1_val_manifest.json
    experiments/results/redivide/splits/split_summary.json

Usage
    python scripts/redivide_splits.py
"""

from __future__ import annotations

import csv
import hashlib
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
METADATA_PATH = PROJECT_ROOT / "data/processed/metadata.csv"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
SEED = 42
TEST_SIZE = 1929
VALIDATION_FRACTION = 0.1
SPLIT_VERSION = "strict_9to1_v1"
SPEAKER_HASH_PREFIX = "emovoice-strict9to1-v1:"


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


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_metadata_alignment(sample_ids, emotions, speakers, origin) -> None:
    """Fail loudly when metadata.csv and features.npz describe different samples.

    ``evaluate_ser.py`` reads ``features.npz`` while ``evaluate_text.py`` reads
    ``metadata.csv``; a frozen split is only usable if both files agree on
    sample ids, speakers, emotions and the original split.
    """
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"metadata not found: {METADATA_PATH}")

    with METADATA_PATH.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    metadata = {row["sample_id"]: row for row in rows}
    if len(metadata) != len(rows):
        raise ValueError("duplicate sample_id in metadata.csv")

    feature_ids = set(sample_ids)
    missing = feature_ids - set(metadata)
    extra = set(metadata) - feature_ids
    if missing or extra:
        raise ValueError(
            "metadata/features sample_id mismatch: "
            f"{len(missing)} missing from metadata, {len(extra)} not in features"
        )

    mismatched = [
        sid
        for sid, emotion, speaker, part in zip(sample_ids, emotions, speakers, origin)
        if metadata[sid]["emotion"] != emotion
        or metadata[sid]["speaker_id"] != speaker
        or metadata[sid]["split"] != part
    ]
    if mismatched:
        raise ValueError(
            f"metadata/features disagree on {len(mismatched)} rows, "
            f"e.g. {mismatched[:3]}"
        )
    print(f"metadata alignment: {len(metadata)} sample ids match features.npz", flush=True)


def select_validation_speakers(speakers, origin, emotions, fraction) -> list[str]:
    """Pick speakers from the official train block for a speaker-disjoint val.

    Speakers are ranked by a stable SHA-256 of their id, then added until the
    validation block reaches ``fraction`` of the train samples and every label
    is represented. Test speakers are never candidates.
    """
    train_mask = origin == "train"
    ranked = sorted(
        set(speakers[train_mask].tolist()),
        key=lambda speaker: hashlib.sha256(
            f"{SPEAKER_HASH_PREFIX}{speaker}".encode()
        ).hexdigest(),
    )
    target = max(1, int(round(fraction * int(train_mask.sum()))))

    chosen: list[str] = []
    val_count = 0
    for speaker in ranked:
        chosen.append(speaker)
        val_count += int(np.sum(train_mask & (speakers == speaker)))
        covered = set(
            emotions[train_mask & np.isin(speakers, chosen)].tolist()
        )
        if val_count >= target and set(DATASET_LABELS) <= covered:
            break

    overlap = set(chosen) & set(speakers[origin == "test"].tolist())
    if overlap:
        raise ValueError(f"validation speakers overlap test speakers: {sorted(overlap)}")
    return chosen


def save_frozen_strict(
    name: str,
    sample_ids,
    emotions,
    speakers,
    assignment,
    version: str,
    rule: dict,
) -> dict:
    """Write the frozen train/val/test manifest with counts, overlaps and hash."""
    keep = np.asarray(assignment) != ""
    sample_ids = np.asarray(sample_ids)[keep]
    emotions = np.asarray(emotions)[keep]
    speakers = np.asarray(speakers)[keep]
    assignment = np.asarray(assignment)[keep]

    path = OUT_DIR / f"{name}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sample_id", "emotion", "speaker_id", "split"])
        for sid, emotion, speaker, part in zip(sample_ids, emotions, speakers, assignment):
            writer.writerow([sid, emotion, speaker, part])

    parts = ("train", "val", "test")
    class_counts = {
        part: {
            label: int(np.sum((assignment == part) & (emotions == label)))
            for label in DATASET_LABELS
        }
        for part in parts
    }
    speakers_by_part = {
        part: set(speakers[assignment == part].tolist()) for part in parts
    }
    overlaps = {
        f"{first}_{second}": sorted(speakers_by_part[first] & speakers_by_part[second])
        for index, first in enumerate(parts)
        for second in parts[index + 1 :]
    }

    manifest = {
        "version": version,
        "protocol": name,
        "source": "data/processed/features.npz",
        "csv": str(path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(path),
        "rule": rule,
        "counts": {part: int((assignment == part).sum()) for part in parts},
        "speakers": {part: len(speakers_by_part[part]) for part in parts},
        "class_counts": class_counts,
        "speaker_overlap": overlaps,
    }
    (OUT_DIR / f"{name}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[{name}] train {manifest['counts']['train']} / "
        f"val {manifest['counts']['val']} / test {manifest['counts']['test']} | "
        f"overlap {overlaps}",
        flush=True,
    )
    return manifest


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    sample_ids = data["sample_id"].astype(str)
    emotions = data["emotion"].astype(str)
    speakers = data["speaker_id"].astype(str)
    origin = data["split"].astype(str)

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample_id in features.npz")

    check_metadata_alignment(sample_ids, emotions, speakers, origin)

    # --- strict: reuse the official G-group split, drop val ---
    strict = np.where(origin == "train", "train", np.where(origin == "test", "test", ""))
    strict_summary = save_split("strict_9to1", sample_ids, emotions, speakers, strict)

    # --- frozen main protocol: strict train/test plus speaker-disjoint val ---
    val_speakers = select_validation_speakers(
        speakers, origin, emotions, VALIDATION_FRACTION
    )
    train_mask = origin == "train"
    frozen = np.full(len(sample_ids), "", dtype=object)
    frozen[origin == "test"] = "test"
    frozen[train_mask] = "train"
    frozen[train_mask & np.isin(speakers, val_speakers)] = "val"
    frozen_summary = save_frozen_strict(
        "strict_9to1_val",
        sample_ids,
        emotions,
        speakers,
        frozen,
        SPLIT_VERSION,
        {
            "base": "official G-group train/test; official val block unused",
            "validation": "speaker-disjoint SHA-256 ranking inside official train",
            "speaker_hash_prefix": SPEAKER_HASH_PREFIX,
            "validation_fraction": VALIDATION_FRACTION,
            "validation_speakers": val_speakers,
            "official_val_note": "official val shares speakers with test, so it cannot be used",
        },
    )
    frozen_summary["legacy_no_val_csv"] = {
        "csv": strict_summary["path"],
        "sha256": sha256_file(PROJECT_ROOT / strict_summary["path"]),
    }
    (OUT_DIR / "strict_9to1_val_manifest.json").write_text(
        json.dumps(frozen_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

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
        "strict_9to1_val": frozen_summary,
    }
    (OUT_DIR / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nsaved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
