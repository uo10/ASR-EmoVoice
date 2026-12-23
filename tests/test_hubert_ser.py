"""Tests for the frozen HuBERT Base + SVM acoustic backend."""

import os
from pathlib import Path

import numpy as np
import pytest

from acoustic import hubert_ser
from core.schemas import DATASET_LABELS, AudioSample

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StubSVC:
    """Minimal ``decision_function`` stand-in with a configurable class order."""

    def __init__(self, classes, scores):
        self.classes_ = np.asarray(classes)
        self._scores = np.asarray(scores, dtype=np.float64)
        self.seen_shapes: list[tuple[int, ...]] = []

    def decision_function(self, X):
        self.seen_shapes.append(np.asarray(X).shape)
        return np.tile(self._scores, (len(X), 1))


def make_bundle(classes=None, scores=None):
    classes = list(classes) if classes is not None else list(DATASET_LABELS)
    if scores is None:
        scores = np.zeros(len(classes))
    return {
        "pipeline": StubSVC(classes, scores),
        "labels": list(DATASET_LABELS),
        "classes": classes,
        "feature_kind": "hubert_mean_pooled",
    }


def install_bundle(monkeypatch, tmp_path, bundle):
    monkeypatch.setattr(hubert_ser, "MODELS_DIR", tmp_path)
    (tmp_path / "acoustic_hubert_svm.joblib").write_bytes(b"stub")
    calls = {"count": 0}

    def fake_load(_path):
        calls["count"] += 1
        return bundle

    monkeypatch.setattr("joblib.load", fake_load)
    return calls


@pytest.fixture(autouse=True)
def clear_caches():
    hubert_ser._BUNDLE_CACHE.clear()
    hubert_ser._ENCODER_CACHE.clear()
    yield
    hubert_ser._BUNDLE_CACHE.clear()
    hubert_ser._ENCODER_CACHE.clear()


def test_probabilities_follow_label_order():
    classes = ["fearful", "disgusted", "surprised", "neutral", "angry", "sad", "happy"]
    scores = {label: 0.0 for label in classes}
    scores["happy"] = 12.0
    bundle = make_bundle(classes, [scores[label] for label in classes])

    probabilities = hubert_ser.probabilities_from_embedding(
        np.zeros(768, dtype=np.float32), bundle
    )

    assert probabilities.shape == (7,)
    assert probabilities.sum() == pytest.approx(1.0)
    assert DATASET_LABELS[int(np.argmax(probabilities))] == "happy"
    assert probabilities[DATASET_LABELS.index("happy")] > 0.99
    assert bundle["pipeline"].seen_shapes == [(1, 768)]


def test_scores_shape_is_validated():
    classes = list(DATASET_LABELS)
    bundle = make_bundle(classes)
    bundle["pipeline"]._scores = np.zeros(6)

    with pytest.raises(ValueError, match="decision_function returned shape"):
        hubert_ser.probabilities_from_embedding(np.zeros(768), bundle)


def test_missing_bundle_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(hubert_ser, "MODELS_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="HuBERT classifier bundle not found"):
        hubert_ser.load_bundle()


def test_partial_classes_are_rejected(monkeypatch, tmp_path):
    partial = [label for label in DATASET_LABELS if label != "fearful"]
    install_bundle(monkeypatch, tmp_path, make_bundle(partial, np.zeros(len(partial))))

    with pytest.raises(ValueError, match="does not cover all seven labels"):
        hubert_ser.load_bundle()


def test_bundle_loaded_once(monkeypatch, tmp_path):
    calls = install_bundle(monkeypatch, tmp_path, make_bundle())

    hubert_ser.load_bundle()
    hubert_ser.load_bundle()

    assert calls["count"] == 1
    assert len(hubert_ser._BUNDLE_CACHE) == 1


def test_missing_encoder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="HuBERT encoder not found"):
        hubert_ser.load_encoder(tmp_path / "absent")


def test_empty_waveform_raises(monkeypatch, tmp_path):
    install_bundle(monkeypatch, tmp_path, make_bundle())

    with pytest.raises(ValueError, match="empty waveform"):
        hubert_ser.predict_acoustic(AudioSample(np.array([], dtype=np.float32)))


@pytest.mark.skipif(
    os.getenv("EMOVOICE_RUN_HUBERT_SMOKE") != "1",
    reason="set EMOVOICE_RUN_HUBERT_SMOKE=1 to run the real HuBERT smoke",
)
def test_real_smoke():
    bundle = hubert_ser.bundle_path()
    encoder = hubert_ser.DEFAULT_ENCODER_DIR
    features_path = PROJECT_ROOT / "data/processed/features.npz"
    if not bundle.is_file() or not (encoder / "config.json").is_file() or not features_path.is_file():
        pytest.skip("local HuBERT artifacts unavailable (BLOCKED)")

    data = dict(np.load(features_path, allow_pickle=False))
    audio_path = PROJECT_ROOT / str(data["audio_path"][0])
    if not audio_path.is_file():
        pytest.skip(f"audio file unavailable (BLOCKED): {audio_path}")

    from audio.preprocessing import preprocess

    result = hubert_ser.predict_acoustic(preprocess(str(audio_path)))

    assert result.available is True
    assert result.probabilities.shape == (7,)
    assert np.isfinite(result.probabilities).all()
    assert result.probabilities.sum() == pytest.approx(1.0)
    assert result.label in DATASET_LABELS
    assert result.confidence == pytest.approx(result.probabilities.max())
    assert result.quality == 1.0
    assert result.latency_ms >= 0.0
