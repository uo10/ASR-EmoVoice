"""Tests for experiments/refresh_metrics.py on synthetic archived predictions."""

from __future__ import annotations

import csv
import json

import pytest

from core.schemas import DATASET_LABELS
from experiments.refresh_metrics import PREDICTION_COLUMNS, refresh_protocol

PROTOCOL = "strict_9to1"


def write_split(results_dir):
    manifest = results_dir / "splits" / f"{PROTOCOL}.csv"
    manifest.parent.mkdir(parents=True)
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "emotion", "speaker_id", "split"])
        writer.writerow(["train-1", "neutral", "01", "train"])
        writer.writerow(["test-1", "happy", "02", "test"])
        writer.writerow(["test-2", "sad", "03", "test"])


def write_predictions(results_dir, *, order=("test-1", "test-2")):
    target = results_dir / "toy" / PROTOCOL / "predictions.csv"
    target.parent.mkdir(parents=True)
    rows = {
        "test-1": [
            "test-1",
            "test",
            "happy",
            "True",
            "0.9",
            *[f"{0.1 / 6:.6f}"] * 6,
            "happy",
            "1.0",
            "1.0",
        ],
        "test-2": ["test-2", "test", "sad", "False", *[""] * 7, "uncertain", "0.0", "0.0"],
    }
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(PREDICTION_COLUMNS)
        for sample_id in order:
            writer.writerow(rows[sample_id])
    return target


def test_rejections_count_as_errors_in_full_set(tmp_path):
    write_split(tmp_path)
    write_predictions(tmp_path)

    summary = refresh_protocol(PROTOCOL, tmp_path, backup=False)

    entry = summary["models"]["toy"]
    assert entry["total"] == 2
    assert entry["available"] == 1
    assert entry["rejected"] == 1
    assert entry["coverage"] == pytest.approx(0.5)
    assert entry["accepted_accuracy"] == pytest.approx(1.0)
    assert entry["full_set_accuracy"] == pytest.approx(0.5)
    assert entry["full_set_macro_f1"] == pytest.approx(1.0 / len(DATASET_LABELS))
    assert entry["rejected_by_true_class"]["sad"] == 1
    assert entry["rejected_by_true_class"]["happy"] == 0

    metrics = json.loads(
        (tmp_path / "toy" / PROTOCOL / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["accepted_metrics"]["per_class_support"]["sad"] == 0
    assert sum(metrics["accepted_metrics"]["per_class_support"].values()) == 1
    assert sum(metrics["full_set_metrics"]["per_class_support"].values()) == 2
    matrix = metrics["confusion_matrix"]["matrix"]
    assert len(matrix) == len(DATASET_LABELS)
    assert sum(sum(row) for row in matrix) == 1
    assert "sha256" in metrics["split_manifest"]


def test_prediction_order_must_match_frozen_split(tmp_path):
    write_split(tmp_path)
    write_predictions(tmp_path, order=("test-2", "test-1"))

    with pytest.raises(ValueError, match="order must match the frozen split"):
        refresh_protocol(PROTOCOL, tmp_path, backup=False)


def test_archived_accuracy_mismatch_is_rejected(tmp_path):
    write_split(tmp_path)
    write_predictions(tmp_path)
    legacy = tmp_path / "toy" / PROTOCOL / "metrics.json"
    legacy.write_text(json.dumps({"test": {"accuracy": 0.99}}), encoding="utf-8")

    with pytest.raises(ValueError, match="disagrees with archived"):
        refresh_protocol(PROTOCOL, tmp_path, backup=False)
