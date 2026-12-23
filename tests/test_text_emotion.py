import json
from unittest.mock import Mock, call

import numpy as np
import pytest

from core.schemas import DATASET_LABELS
from semantic import macbert, text_emotion
from semantic.text_emotion import predict_text, predict_text_batch


def one_hot_scores(winner):
    return {label: float(label == winner) for label in reversed(DATASET_LABELS)}


@pytest.mark.parametrize("text", ["", "[laughing]"])
def test_skipped_turn_records_cleanup_time(monkeypatch, text):
    monkeypatch.setattr(text_emotion, "perf_counter", iter([1, 1.003]).__next__)
    result = predict_text(text, backend=Mock())
    assert not result.available
    assert result.latency_ms == pytest.approx(3)


@pytest.mark.parametrize("mixed", [False, True])
def test_batch_skipped_turns_keep_individual_times(monkeypatch, mixed):
    ticks = iter([0, 0.002, 1, 1.004, 2, 3, 3.010])
    monkeypatch.setattr(text_emotion, "perf_counter", ticks.__next__)
    backend = Mock()
    backend.score_batch.return_value = [one_hot_scores("happy")]
    texts = ["", "[laughing]"] + (["hello"] if mixed else [])
    results = predict_text_batch(texts, backend=backend)
    assert [r.latency_ms for r in results[:2]] == pytest.approx([2, 4])
    if mixed:
        backend.score_batch.assert_called_once_with(["hello"])
        assert results[2].latency_ms == pytest.approx(10)
    else:
        backend.score_batch.assert_not_called()


@pytest.mark.parametrize("winner", DATASET_LABELS)
def test_one_hot_maps_to_fusion_index(winner):
    backend = Mock()
    backend.score.return_value = one_hot_scores(winner)

    result = predict_text("测试语句", backend=backend)

    expected = np.zeros(7)
    expected[DATASET_LABELS.index(winner)] = 1.0
    np.testing.assert_array_equal(result.probabilities, expected)
    assert result.label == winner
    assert result.confidence == 1.0
    assert result.available


def test_reorders_experiment_scores_by_label():
    class Backend:
        def score(self, text):
            assert text == "你先说完。"
            return {
                "neutral": 0.55,
                "happy": 0.02,
                "sad": 0.03,
                "angry": 0.20,
                "surprised": 0.04,
                "disgusted": 0.05,
                "fearful": 0.11,
            }

    result = predict_text("[over/你]先说完。[laughing]", backend=Backend())

    np.testing.assert_allclose(
        result.probabilities, [0.02, 0.03, 0.20, 0.55, 0.04, 0.05, 0.11]
    )
    assert result.label == "neutral"
    assert result.confidence == 0.55
    assert result.available


@pytest.mark.parametrize("text", ["", " \t\n", "[laughing] [crying]"])
def test_empty_transcript_does_not_load_model(monkeypatch, text):
    loader = Mock()
    monkeypatch.setattr(text_emotion, "_load_backend", loader)

    result = predict_text(text)

    loader.assert_not_called()
    assert not result.available
    assert result.label == "uncertain"
    assert result.probabilities is None
    assert result.confidence == 0.0
    assert result.quality == 0.0


@pytest.mark.parametrize("missing", ["surprised", "disgusted", "fearful"])
def test_rejects_incomplete_scores_even_when_sum_is_one(missing):
    backend = Mock()
    scores = one_hot_scores("neutral")
    del scores[missing]
    backend.score.return_value = scores

    with pytest.raises(ValueError, match="all seven emotions"):
        predict_text("你好", backend=backend)


def test_rejects_four_class_checkpoint_before_loading_weights(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    config = {"model_type": "bert", "id2label": dict(enumerate(DATASET_LABELS[:4]))}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="id2label"):
        macbert.MacBERTEmotion(tmp_path, device="cpu")


def test_reuses_model_across_predictions(monkeypatch, tmp_path):
    factory = Mock()
    factory.return_value.score.side_effect = [
        one_hot_scores("happy"),
        one_hot_scores("sad"),
    ]
    monkeypatch.setenv("EMOVOICE_TEXT_EMOTION_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(macbert, "MacBERTEmotion", factory)
    text_emotion._load_backend.cache_clear()
    try:
        assert predict_text("真开心").label == "happy"
        assert predict_text("好难过").label == "sad"
        factory.assert_called_once_with(tmp_path.resolve())
        assert factory.return_value.score.call_args_list == [
            call("真开心"),
            call("好难过"),
        ]
    finally:
        text_emotion._load_backend.cache_clear()


def test_batch_preserves_empty_turns_and_new_emotions():
    backend = Mock()
    backend.score_batch.return_value = [
        one_hot_scores(label) for label in ("surprised", "disgusted", "fearful")
    ]
    results = predict_text_batch(
        ["[laughing]真的？", "", "真恶心", "[crying]", "我害怕"], backend=backend
    )

    backend.score_batch.assert_called_once_with(["真的？", "真恶心", "我害怕"])
    assert [result.label for result in results] == [
        "surprised",
        "uncertain",
        "disgusted",
        "uncertain",
        "fearful",
    ]
    assert [result.available for result in results] == [True, False, True, False, True]


def test_batch_rejects_missing_prediction():
    backend = Mock()
    backend.score_batch.return_value = [one_hot_scores("happy")]
    with pytest.raises(ValueError, match="one score distribution"):
        predict_text_batch(["你好", "再见"], backend=backend)
