"""Join shared EmotionTalk splits with the original five confidence votes."""

import csv
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

from core.schemas import DATASET_LABELS
from scripts.prepare_emotiontalk import split_of
from semantic.text_emotion import _clean_text

# Keep neutral first so seeded initialization assigns the same weights to each label.
LABELS = ("neutral", *(label for label in DATASET_LABELS if label != "neutral"))
LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


def vote_distribution(raters):
    if set(raters) != set("ABCDE"):
        raise ValueError("Expected annotators A-E")
    votes = [0] * len(LABELS)
    for rating in raters.values():
        confidence = str(rating["Confidence_degree"])
        if confidence not in {"1", "3", "5", "7", "9"}:
            raise ValueError(f"Invalid confidence {confidence!r}")
        votes[LABEL_TO_ID[rating["emotion"]]] += int(confidence)
    return [v / sum(votes) for v in votes]


def read_splits(metadata: Path, text_tar: Path):
    splits = {"train": [], "validation": [], "test": []}
    manifest = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["sample_id"]
            if not key or key in manifest:
                raise ValueError(f"Missing or duplicate sample_id: {key}")
            if row["split"] != split_of(key.split("/")[0]):
                raise ValueError(f"Unexpected split for {key}")
            manifest[key] = row

    with tarfile.open(text_tar, "r:*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            record = json.load(archive.extractfile(member))
            path = PurePosixPath(record["file_name"])
            key = path.with_suffix("").as_posix()
            row = manifest.pop(key, None)
            if row is None or row["emotion"] != record["emotion_result"]:
                raise ValueError(f"Duplicate, unknown or mislabeled annotation: {key}")
            text = _clean_text(record["content"])
            if not text:
                raise ValueError(f"Empty transcript: {key}")
            split = "validation" if row["split"] == "val" else row["split"]
            splits[split].append(
                {
                    "text": text,
                    "labels": LABEL_TO_ID[row["emotion"]],
                    "vote_distribution": vote_distribution(record["data"]),
                    "utterance_id": key + ".json",
                    "group": path.parts[0],
                    "dialogue_id": "/".join(path.parts[:2]),
                }
            )
    if manifest:
        raise ValueError(f"Missing annotations for {len(manifest)} samples")
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty {name} split")
        rows.sort(key=lambda row: row["utterance_id"])
    return splits


def fingerprint(splits):
    data = json.dumps(splits, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()
