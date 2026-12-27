"""Recompute SER metrics from archived prediction CSV files.

The re-divided experiment runs stored predictions before the accepted/full-set
metric split was introduced. Re-running the models is unnecessary: every run
kept a 14-column prediction CSV, so both metric groups can be derived from
those files without touching audio or weights.

Outputs, for every ``*_predictions.csv`` under
``experiments/results/redivide/<group>/<protocol>/``:

* the sibling metrics JSON is rewritten with ``accepted_metrics``,
  ``full_set_metrics``, per-class support, rejected counts and a 7x7
  confusion matrix (accepted samples only);
* the first rewrite keeps the previous JSON next to it as ``*_legacy.json``;
* a consolidated ``metrics_summary_<protocol>.json`` is written under
  ``experiments/results/redivide/`` for hand-off to the fusion owner.

Usage:
    python experiments/refresh_metrics.py --protocol strict_9to1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import confusion_matrix, recall_score

from core.schemas import DATASET_LABELS, UNCERTAIN_LABEL
from experiments.evaluate_ser import PREDICTION_COLUMNS, compute_metrics

DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiments/results/redivide"

# Legacy keys replaced by the recomputed metric groups.
REPLACED_KEYS = {
    "test",
    "metrics",
    "total",
    "available",
    "rejected",
    "coverage",
    "accepted_metrics",
    "full_set_metrics",
    "rejected_by_true_class",
    "confusion",
    "confusion_matrix",
    "scoring",
    "source_predictions",
    "split_manifest",
    "generated_at",
}

CONFUSION_NOTE = (
    "7x7 matrix over accepted samples only; rejected samples are counted in "
    "full_set_metrics and rejected_by_true_class"
)


def display_path(path: Path) -> str:
    """Return a project-relative path when possible, otherwise the absolute path."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_test_split(protocol: str, results_dir: Path) -> tuple[list[str], dict[str, str], Path]:
    """Return test sample ids in frozen order, their labels, and the manifest path."""
    manifest = results_dir / "splits" / f"{protocol}.csv"
    if not manifest.is_file():
        raise ValueError(f"frozen split manifest not found: {manifest}")

    sample_ids: list[str] = []
    truths: dict[str, str] = {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"].strip() != "test":
                continue
            sample_id = row["sample_id"].strip()
            sample_ids.append(sample_id)
            truths[sample_id] = row["emotion"].strip()

    if not sample_ids:
        raise ValueError(f"no test rows in {manifest}")
    return sample_ids, truths, manifest


def read_predictions(path: Path, sample_ids: list[str], truths: dict[str, str]) -> list[dict]:
    """Parse one prediction CSV and validate it against the frozen split."""
    if not path.is_file():
        raise ValueError(f"prediction file not found: {path}")

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        if header != PREDICTION_COLUMNS:
            raise ValueError(
                f"{path.name}: unexpected columns {header}, expected {PREDICTION_COLUMNS}"
            )
        records = list(reader)

    if len(records) != len(sample_ids):
        raise ValueError(
            f"{path.name}: {len(records)} rows, frozen test split has {len(sample_ids)}"
        )

    rows: list[dict] = []
    for position, (record, sample_id) in enumerate(zip(records, sample_ids)):
        found = record["sample_id"].strip()
        if found != sample_id:
            raise ValueError(
                f"{path.name}: row {position} is {found}, expected {sample_id} "
                "(prediction order must match the frozen split)"
            )

        truth = record["y_true"].strip()
        if truth != truths[sample_id]:
            raise ValueError(
                f"{path.name}: row {sample_id} truth {truth!r}, manifest has "
                f"{truths[sample_id]!r}"
            )

        available = record["available"].strip().lower() == "true"
        label = record["pred_label"].strip()
        if available and label not in DATASET_LABELS:
            raise ValueError(f"{path.name}: row {sample_id} has label {label!r}")
        if not available and label != UNCERTAIN_LABEL:
            raise ValueError(
                f"{path.name}: rejected row {sample_id} must use {UNCERTAIN_LABEL!r}, "
                f"found {label!r}"
            )

        rows.append(
            {
                "truth": truth,
                "result": SimpleNamespace(available=available, label=label),
            }
        )
    return rows


def legacy_accuracy(legacy: dict) -> float | None:
    """Extract the accuracy recorded by the previous pipeline, if any."""
    for section, key in (
        ("test", "accuracy"),
        ("metrics", "accuracy"),
        ("accepted_metrics", "accuracy"),
        ("accuracy", None),
    ):
        if key is None:
            value = legacy.get(section)
        else:
            block = legacy.get(section)
            value = block.get(key) if isinstance(block, dict) else None
        if isinstance(value, (int, float)):
            return float(value)
    return None


def refresh_file(
    predictions_path: Path,
    metrics_path: Path,
    sample_ids: list[str],
    truths: dict[str, str],
    manifest: Path,
    *,
    backup: bool = True,
) -> dict:
    """Recompute one metrics JSON in place and return its summary entry."""
    rows = read_predictions(predictions_path, sample_ids, truths)
    metrics = compute_metrics(rows)

    if metrics["accepted_metrics"] is not None:
        accepted = [row for row in rows if row["result"].available]
        y_true_accepted = [row["truth"] for row in accepted]
        y_pred_accepted = [row["result"].label for row in accepted]
        metrics["accepted_metrics"]["per_class_recall"] = {
            label: float(score)
            for label, score in zip(
                DATASET_LABELS,
                recall_score(
                    y_true_accepted,
                    y_pred_accepted,
                    labels=list(DATASET_LABELS),
                    average=None,
                    zero_division=0,
                ),
            )
        }
        matrix = confusion_matrix(
            y_true_accepted,
            y_pred_accepted,
            labels=list(DATASET_LABELS),
        ).tolist()
    else:
        matrix = []

    metrics["full_set_metrics"]["per_class_support"] = {
        label: int(np.sum([row["truth"] == label for row in rows]))
        for label in DATASET_LABELS
    }
    metrics["confusion_matrix"] = {
        "labels": list(DATASET_LABELS),
        "matrix": matrix,
        "scope": CONFUSION_NOTE,
    }
    metrics["scoring"] = {
        **metrics["scoring"],
        "confusion_matrix": CONFUSION_NOTE,
        "support": "per-class sample counts; accepted support sums to available, "
        "full-set support sums to total",
    }

    legacy: dict = {}
    if metrics_path.is_file():
        legacy = json.loads(metrics_path.read_text(encoding="utf-8"))
        # Only keep a copy of a file that has not been refreshed yet.
        if backup and "source_predictions" not in legacy:
            backup_path = metrics_path.with_name(f"{metrics_path.stem}_legacy.json")
            if not backup_path.is_file():
                backup_path.write_text(
                    json.dumps(legacy, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        reference = legacy_accuracy(legacy)
        recomputed = metrics["accepted_metrics"] or metrics["full_set_metrics"]
        if reference is not None and abs(reference - recomputed["accuracy"]) > 1e-6:
            raise ValueError(
                f"{metrics_path.name}: recomputed accuracy {recomputed['accuracy']:.6f} "
                f"disagrees with archived {reference:.6f}"
            )

    updated = {key: value for key, value in legacy.items() if key not in REPLACED_KEYS}
    updated.update(metrics)
    updated["source_predictions"] = display_path(predictions_path)
    updated["split_manifest"] = {
        "path": display_path(manifest),
        "sha256": sha256_of(manifest),
    }
    updated["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    metrics_path.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")

    accepted_metrics = updated["accepted_metrics"] or {}
    full_set_metrics = updated["full_set_metrics"]
    return {
        "model": updated.get("model", metrics_path.stem),
        "description": updated.get("description"),
        "predictions": updated["source_predictions"],
        "metrics_file": display_path(metrics_path),
        "total": updated["total"],
        "available": updated["available"],
        "rejected": updated["rejected"],
        "coverage": updated["coverage"],
        "accepted_accuracy": accepted_metrics.get("accuracy"),
        "accepted_macro_f1": accepted_metrics.get("macro_f1"),
        "accepted_per_class_support": accepted_metrics.get("per_class_support"),
        "full_set_accuracy": full_set_metrics["accuracy"],
        "full_set_macro_f1": full_set_metrics["macro_f1"],
        "full_set_per_class_support": full_set_metrics["per_class_support"],
        "rejected_by_true_class": updated["rejected_by_true_class"],
    }


def refresh_protocol(
    protocol: str,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    backup: bool = True,
) -> dict:
    """Recompute every prediction CSV found for one protocol."""
    sample_ids, truths, manifest = load_test_split(protocol, results_dir)
    entries: dict[str, dict] = {}
    skipped: list[str] = []

    for group_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        protocol_dir = group_dir / protocol
        if not protocol_dir.is_dir():
            continue
        for predictions_path in sorted(protocol_dir.glob("*predictions.csv")):
            filename = predictions_path.name
            if filename == "predictions.csv":
                stem = ""
            elif filename.endswith("_predictions.csv"):
                stem = filename[: -len("_predictions.csv")]
            else:
                stem = predictions_path.stem
            metrics_path = protocol_dir / (f"{stem}_metrics.json" if stem else "metrics.json")
            name = stem or group_dir.name
            entries[name] = refresh_file(
                predictions_path,
                metrics_path,
                sample_ids,
                truths,
                manifest,
                backup=backup,
            )
            print(f"refreshed {name:<22} {entries[name]['metrics_file']}", flush=True)

    if not entries:
        skipped.append(f"no predictions under {results_dir} for {protocol}")

    summary = {
        "protocol": protocol,
        "split_manifest": {
            "path": display_path(manifest),
            "sha256": sha256_of(manifest),
            "test_size": len(sample_ids),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": entries,
        "skipped": skipped,
    }
    summary_path = results_dir / f"metrics_summary_{protocol}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary written to {display_path(summary_path)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", default="strict_9to1")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="do not keep the previous metrics JSON as *_metrics_legacy.json",
    )
    args = parser.parse_args()

    summary = refresh_protocol(
        args.protocol, args.results_dir, backup=not args.no_backup
    )

    header = (
        f"{'model':<22} {'acc':>7} {'mf1':>7} "
        f"{'full_acc':>9} {'full_mf1':>9} {'cov':>7} {'rej':>4}"
    )
    print()
    print(header)
    print("-" * len(header))
    for name, entry in sorted(
        summary["models"].items(),
        key=lambda item: item[1]["full_set_macro_f1"],
        reverse=True,
    ):
        print(
            f"{name[:22]:<22} "
            f"{entry['accepted_accuracy'] if entry['accepted_accuracy'] is not None else float('nan'):>7.4f} "
            f"{entry['accepted_macro_f1'] if entry['accepted_macro_f1'] is not None else float('nan'):>7.4f} "
            f"{entry['full_set_accuracy']:>9.4f} {entry['full_set_macro_f1']:>9.4f} "
            f"{entry['coverage']:>7.4f} {entry['rejected']:>4d}"
        )


if __name__ == "__main__":
    main()
