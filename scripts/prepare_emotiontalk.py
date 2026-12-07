"""Build metadata.csv from EmotionTalk Text.tar / Audio.tar and extract wav files.

Usage:
    python scripts/prepare_emotiontalk.py                 # build manifest + extract audio
    python scripts/prepare_emotiontalk.py --skip-extract  # build manifest only
    python scripts/prepare_emotiontalk.py --force         # overwrite existing wav files
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.schemas import DATASET_LABELS

# Official split: whole dialogue groups are assigned together to avoid speaker overlap.
VAL_GROUPS = frozenset({"G00001", "G00012"})
TEST_GROUPS = frozenset({"G00003", "G00015"})
EXPECTED_SPLIT = {"train": 15413, "val": 1908, "test": 1929}

# Annotation tags may use half-width or full-width brackets.
TAG_RE = re.compile(r"\[[^\]]{0,30}\]|【[^】]{0,30}】")
STRAY_BRACKETS = str.maketrans("", "", "[]【】")


def clean_transcript(text: str) -> str:
    """Remove tags such as [over/], [/over] and [interrupted], keeping plain text."""
    text = TAG_RE.sub("", text)
    text = text.translate(STRAY_BRACKETS)
    return " ".join(text.split())


def split_of(group: str) -> str:
    if group in VAL_GROUPS:
        return "val"
    if group in TEST_GROUPS:
        return "test"
    return "train"


def load_annotations(text_tar: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    unknown_labels: set[str] = set()

    with tarfile.open(text_tar, "r:*") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            payload = json.loads(tar.extractfile(member).read().decode("utf-8"))

            # file_name looks like G00009/G00009_42/G00009_42_14/G00009_42_14_024.txt
            sample_id = PurePosixPath(payload["file_name"]).with_suffix("").as_posix()
            group = sample_id.split("/")[0]
            emotion = str(payload["emotion_result"]).strip().lower()

            if emotion not in DATASET_LABELS:
                unknown_labels.add(emotion)

            rows.append(
                {
                    "sample_id": sample_id,
                    "audio_path": f"data/processed/wav/{sample_id}.wav",
                    "transcript": clean_transcript(payload.get("content", "")),
                    "emotion": emotion,
                    "speaker_id": str(payload.get("speaker_id", "")),
                    "split": split_of(group),
                }
            )

    if unknown_labels:
        raise ValueError(f"labels outside DATASET_LABELS: {sorted(unknown_labels)}")

    rows.sort(key=lambda row: row["sample_id"])
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate sample_id found")

    return rows


def write_metadata(rows: list[dict[str, str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["sample_id", "audio_path", "transcript", "emotion", "speaker_id", "split"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def extract_wavs(audio_tar: Path, wav_root: Path, force: bool) -> tuple[int, int, int]:
    wav_root.mkdir(parents=True, exist_ok=True)
    written = skipped = 0

    with tarfile.open(audio_tar, "r:*") as tar:
        members = [member for member in tar if member.isfile() and member.name.endswith(".wav")]
        total = len(members)

        for index, member in enumerate(members, 1):
            parts = PurePosixPath(member.name).parts
            if "wav" not in parts:
                continue
            inner = parts[parts.index("wav") + 1 :]
            if not inner or any(part in ("", ".", "..") for part in inner):
                continue

            dest = wav_root.joinpath(*inner)
            if dest.exists() and dest.stat().st_size == member.size and not force:
                skipped += 1
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as fh:
                shutil.copyfileobj(src, fh)
            written += 1

            if index % 500 == 0:
                print(f"  progress {written + skipped}/{total}", flush=True)

    return written, skipped, total


def report(rows: list[dict[str, str]]) -> None:
    split_counts = Counter(row["split"] for row in rows)
    emotion_counts = Counter(row["emotion"] for row in rows)
    speaker_counts = Counter(row["speaker_id"] for row in rows)

    print(f"\ntotal rows: {len(rows)}")
    print("split counts:", dict(split_counts))
    print("emotion counts:", {label: emotion_counts[label] for label in DATASET_LABELS})
    print("speakers:", len(speaker_counts))

    if dict(split_counts) != EXPECTED_SPLIT:
        raise ValueError(
            f"split counts differ from the official ones: "
            f"{dict(split_counts)} != {EXPECTED_SPLIT}"
        )

    print("\nexamples:")
    for row in rows[:2]:
        print(" ", row)


def verify_files(rows: list[dict[str, str]]) -> None:
    missing = [
        row["audio_path"]
        for row in rows
        if not (PROJECT_ROOT / row["audio_path"]).exists()
    ]
    print(f"\nmissing audio files: {len(missing)}")
    if missing:
        for path in missing[:10]:
            print("  ", path)
        raise FileNotFoundError(f"{len(missing)} rows have no matching wav file")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the EmotionTalk metadata.csv and extract wav files"
    )
    parser.add_argument(
        "--text-tar",
        type=Path,
        default=PROJECT_ROOT / "data/raw/EmotionTalk/Text.tar",
    )
    parser.add_argument(
        "--audio-tar",
        type=Path,
        default=PROJECT_ROOT / "data/raw/EmotionTalk/Audio.tar",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "data/processed/metadata.csv",
    )
    parser.add_argument(
        "--wav-root",
        type=Path,
        default=PROJECT_ROOT / "data/processed/wav",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="build the manifest only and skip audio extraction",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing wav files")
    args = parser.parse_args()

    if not args.text_tar.exists():
        sys.exit(f"not found: {args.text_tar}")
    if not args.skip_extract and not args.audio_tar.exists():
        sys.exit(f"not found: {args.audio_tar}")

    print(f"reading annotations: {args.text_tar}")
    rows = load_annotations(args.text_tar)
    write_metadata(rows, args.out_csv)
    print(f"wrote: {args.out_csv} ({len(rows)} rows)")
    report(rows)

    if args.skip_extract:
        return

    free_gb = shutil.disk_usage(args.wav_root.parent).free / 1024**3
    if free_gb < 10:
        sys.exit(
            f"only {free_gb:.1f} GB free, at least 10 GB required; extraction aborted"
        )

    print(f"\nextracting audio: {args.audio_tar} -> {args.wav_root}")
    written, skipped, total = extract_wavs(args.audio_tar, args.wav_root, args.force)
    print(f"written {written}, skipped existing {skipped}, total wav in tar {total}")

    verify_files(rows)


if __name__ == "__main__":
    main()
