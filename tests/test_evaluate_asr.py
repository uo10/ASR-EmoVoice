import csv
import json
import sys
from types import SimpleNamespace

import pytest

from core.schemas import DATASET_LABELS
from experiments import evaluate_asr as ev
from experiments.evaluate_ser import SCORING_RULES


@pytest.mark.parametrize(
    ("ref", "hyp", "distance"),
    [
        ("你好", "你很好", 1),
        ("你好", "你", 1),
        ("你好", "您好", 1),
        ("你好", "你好", 0),
        ("", "你好", 2),
        ("你好", "", 2),
        ("", "", 0),
        ("kitten", "sitting", 3),
    ],
)
def test_edit_distance(ref, hyp, distance):
    assert ev.edit_distance(ref, hyp) == distance


def test_normalization():
    assert ev.normalize_text(" 你好，ＡbＣ！\n１２３。🙂") == "你好abc123"
    assert ev.corpus_cer(["你 好！", "Ａ"], ["你好", "a"])["cer"] == 0


def test_cer_sums_edits_before_dividing():
    stats = ev.corpus_cer(["甲乙丙", "丁", "…"], ["甲乙丙", "", "啊"])
    assert stats == dict(
        reference_chars=4, edits=2, cer=0.5, empty_references=1, empty_hypotheses=1
    )
    assert ev.corpus_cer([""], ["啊"])["cer"] is None
    assert ev.corpus_cer([""], [""])["cer"] is None
    assert ev.corpus_cer(["甲"], ["甲乙丙"])["cer"] == 2
    with pytest.raises(ValueError):
        ev.corpus_cer(["甲"], [])


def test_paired_evaluation(tmp_path, monkeypatch):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text(
        "sample_id,split,transcript,emotion,audio_path\n"
        "b,test,再见,sad,b.wav\na,test,你好！,happy,a.wav\n"
        "c,val,再见,sad,c.wav\n",
        encoding="utf-8",
    )
    calls = []

    def recognize(samples):
        calls.extend(samples)
        return [{"a": "<|zh|>你好[happy]", "b": "[laughing]"}[s] for s in samples]

    def classify(texts):
        return [
            {
                label: float(label == ("sad" if t == "再见" else "happy"))
                for label in DATASET_LABELS
            }
            for t in texts
        ]

    monkeypatch.setattr(ev, "read_audio", lambda path: path.stem)
    monkeypatch.setattr(
        ev, "QwenASR", lambda *a, **kw: SimpleNamespace(recognize_batch=recognize)
    )
    monkeypatch.setattr(
        ev, "MacBERTEmotion", lambda *a, **kw: SimpleNamespace(score_batch=classify)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--metadata",
            str(metadata),
            "--results-dir",
            str(tmp_path),
            "--batch-size",
            "1",
        ],
    )
    ev.main()
    assert calls == ["a", "b"]
    summary = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert summary["human"]["full_accuracy"] == 1
    assert summary["human"]["full_macro_f1"] == pytest.approx(2 / 7)
    asr = summary["asr"]
    assert asr["coverage"] == asr["cer"] == asr["full_accuracy"] == 0.5
    assert asr["accepted_metrics"]["accuracy"] == 1
    assert asr["full_macro_f1"] == pytest.approx(1 / 7)
    for source in ("human", "asr"):
        scores = summary[source]
        assert scores["scoring"] == SCORING_RULES
        assert scores["labels"] == list(DATASET_LABELS)
        matrix = scores["confusion_matrix"]
        assert len(matrix) == 7 and all(len(row) == 7 for row in matrix)
        assert matrix[0][0] == 1
        assert matrix[1][1] == int(source == "human")
        assert scores["full_set_metrics"]["per_class_support"]["sad"] == 1
        assert scores["accepted_metrics"]["per_class_support"]["sad"] == int(
            source == "human"
        )
        assert scores["rejected_by_true_class"]["sad"] == int(source == "asr")
        assert (
            (tmp_path / f"{source}_confusion.png").read_bytes().startswith(b"\x89PNG")
        )
    for name in ["human_predictions", "asr_predictions", "transcripts"]:
        with (tmp_path / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            assert [row["sample_id"] for row in csv.DictReader(f)] == calls


def test_qwen_batch_preserves_empty_outputs_and_checks_size():
    from unittest.mock import Mock

    import numpy as np

    from core.schemas import AudioSample

    model = ev.QwenASR.__new__(ev.QwenASR)
    model._model = Mock()
    assert model.recognize_batch([]) == []
    model._model.transcribe.assert_not_called()
    samples = [AudioSample(np.zeros(20)), AudioSample(np.ones(30))]
    model._model.transcribe.return_value = [
        SimpleNamespace(text=""),
        SimpleNamespace(text="你好"),
    ]
    assert model.recognize_batch(samples) == ["", "你好"]
    model._model.transcribe.assert_called_once_with(
        audio=[(s.waveform, 16000) for s in samples], language=None
    )
    model._model.transcribe.return_value = []
    with pytest.raises(ValueError, match="one transcript"):
        model.recognize_batch(samples)
