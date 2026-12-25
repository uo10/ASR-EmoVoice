"""Tests for the accepted-only vs full-set scoring contract."""

from pathlib import Path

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

    assert set(accepted) == {
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "per_class_f1",
        "per_class_support",
    }
    assert set(full_set) == {"accuracy", "macro_f1", "weighted_f1", "per_class_f1"}
    assert accepted["accuracy"] == pytest.approx(1.0)
    assert full_set["accuracy"] == pytest.approx(1.0)


def test_per_class_support_sums_to_available():
    rows = [
        make_row("happy", "happy"),
        make_row("happy", "sad"),
        make_row("sad", "sad"),
        make_row("angry", "angry", available=False),
    ]
    metrics = compute_metrics(rows)
    support = metrics["accepted_metrics"]["per_class_support"]

    assert list(support) == list(DATASET_LABELS)
    assert sum(support.values()) == metrics["available"] == 3
    assert support["happy"] == 2
    assert support["sad"] == 1
    # The only angry sample was rejected, so it is absent from the accepted support.
    assert support["angry"] == 0


def test_missing_class_support_stays_zero():
    rows = [make_row("happy", "happy"), make_row("sad", "sad")]
    metrics = compute_metrics(rows)
    support = metrics["accepted_metrics"]["per_class_support"]

    assert list(support) == list(DATASET_LABELS)
    assert support["angry"] == 0
    assert support["neutral"] == 0
    assert support["fearful"] == 0
    assert sum(support.values()) == 2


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


def test_hubert_backend_is_available(monkeypatch, tmp_path):
    """The hubert backend delegates to acoustic.hubert_ser on preprocessed audio."""
    from experiments import evaluate_ser

    calls = []

    class FakeResult:
        available = True
        label = "happy"
        probabilities = np.eye(7)[0]
        latency_ms = 1.0
        quality = 1.0

    monkeypatch.setattr(
        "audio.preprocessing.preprocess", lambda path: calls.append(("pre", path)) or "audio"
    )
    monkeypatch.setattr(
        "acoustic.hubert_ser.predict_acoustic",
        lambda audio: calls.append(("predict", audio)) or FakeResult(),
    )

    result = evaluate_ser.predict_hubert("data/processed/wav/x.wav")

    assert result.label == "happy"
    assert [kind for kind, _ in calls] == ["pre", "predict"]
    assert Path(calls[0][1]).as_posix().endswith("data/processed/wav/x.wav")
    assert calls[1][1] == "audio"
