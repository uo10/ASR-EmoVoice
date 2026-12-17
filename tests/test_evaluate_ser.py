"""Tests for the accepted-only vs full-set scoring contract."""

import numpy as np
import pytest

from core.schemas import DATASET_LABELS, UNCERTAIN_LABEL, EmotionResult
from experiments.evaluate_ser import compute_metrics


def make_row(truth: str, label: str, available: bool = True) -> dict:
    if available:
        probabilities = np.zeros(len(DATASET_LABELS))
        probabilities[DATASET_LABELS.index(label)] = 1.0
        result = EmotionResult(probabilities, label, 1.0, 0.0, available=True)
    else:
        result = EmotionResult(None, UNCERTAIN_LABEL, 0.0, 0.0, available=False)
    return {"sample_id": f"sample-{truth}-{label}-{available}", "truth": truth, "result": result}


def test_summary_exposes_both_metric_groups():
    metrics = compute_metrics([make_row("happy", "happy"), make_row("sad", "sad")])
    accepted = metrics["accepted_metrics"]
    full_set = metrics["full_set_metrics"]

    for block in (accepted, full_set):
        assert set(block) == {"accuracy", "macro_f1", "weighted_f1", "per_class_f1"}
    assert accepted["accuracy"] == pytest.approx(1.0)
    assert full_set["accuracy"] == pytest.approx(1.0)


def test_full_set_accuracy_counts_rejections_as_errors():
    rows = [
        make_row("happy", "happy"),
        make_row("sad", "sad"),
        make_row("angry", "angry"),
        make_row("angry", "angry", available=False),
    ]
    metrics = compute_metrics(rows)

    assert metrics["coverage"] == pytest.approx(0.75)
    assert metrics["rejected"] == 1
    assert metrics["accepted_metrics"]["accuracy"] == pytest.approx(1.0)
    assert metrics["full_set_metrics"]["accuracy"] == pytest.approx(0.75)
    assert (
        metrics["full_set_metrics"]["accuracy"]
        < metrics["accepted_metrics"]["accuracy"]
    )


def test_rejection_only_penalises_the_true_class():
    rows = [
        make_row("happy", "happy"),
        make_row("sad", "sad"),
        make_row("sad", "sad"),
        make_row("sad", "sad", available=False),
    ]
    metrics = compute_metrics(rows)

    assert metrics["accepted_metrics"]["macro_f1"] == pytest.approx(2 / 7)
    # sad: TP=2, FP=0, FN=1 (the rejected sample) -> F1 = 4/5.
    assert metrics["full_set_metrics"]["per_class_f1"]["sad"] == pytest.approx(0.8)
    assert metrics["full_set_metrics"]["per_class_f1"]["happy"] == pytest.approx(1.0)
    assert metrics["rejected_by_true_class"] == {
        label: int(label == "sad") for label in DATASET_LABELS
    }
    assert (
        metrics["full_set_metrics"]["macro_f1"]
        < metrics["accepted_metrics"]["macro_f1"]
    )


def test_all_rejected_still_reports_full_set_metrics():
    rows = [make_row("happy", "happy", available=False)]
    metrics = compute_metrics(rows)

    assert metrics["coverage"] == pytest.approx(0.0)
    assert metrics["accepted_metrics"] is None
    assert metrics["full_set_metrics"]["accuracy"] == pytest.approx(0.0)
    assert metrics["full_set_metrics"]["macro_f1"] == pytest.approx(0.0)
