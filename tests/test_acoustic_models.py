"""Tests for the traditional acoustic inference entry (issue #10, B1-04)."""

from pathlib import Path

import numpy as np
import pytest

from acoustic import traditional_ser
from core.schemas import DATASET_LABELS, AudioSample, EmotionResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StubPipeline:
    """Minimal ``predict_proba`` stand-in with a configurable class order."""

    def __init__(self, classes, probabilities):
        self.classes_ = np.asarray(classes)
        self._probabilities = np.asarray(probabilities, dtype=np.float64)
        self.seen_shapes: list[tuple[int, ...]] = []

    def predict_proba(self, X):
        self.seen_shapes.append(np.asarray(X).shape)
        return np.tile(self._probabilities, (len(X), 1))


def make_bundle(classes=None, probabilities=None, feature_slice=(0, 89)):
    classes = list(classes) if classes is not None else list(DATASET_LABELS)
    if probabilities is None:
        probabilities = np.full(len(classes), 1.0 / len(classes))
    return {
        "pipeline": StubPipeline(classes, probabilities),
        "labels": list(DATASET_LABELS),
        "classes": classes,
        "feature_slice": list(feature_slice),
    }


def install_bundle(monkeypatch, tmp_path, bundle, name="fake"):
    monkeypatch.setattr(traditional_ser, "MODELS_DIR", tmp_path)
    (tmp_path / f"acoustic_{name}.joblib").write_bytes(b"stub")
    calls = {"count": 0}

    def fake_load(_path):
        calls["count"] += 1
        return bundle

    monkeypatch.setattr("joblib.load", fake_load)
    return calls


def fixed_audio():
    return AudioSample(waveform=np.zeros(16000, dtype=np.float32), sample_rate=16000)


@pytest.fixture(autouse=True)
def clear_bundle_cache():
    traditional_ser._BUNDLE_CACHE.clear()
    yield
    traditional_ser._BUNDLE_CACHE.clear()


def test_probabilities_reordered_by_label_name(monkeypatch, tmp_path):
    classes = ["fearful", "disgusted", "surprised", "neutral", "angry", "sad", "happy"]
    values = {"happy": 0.4, "sad": 0.2, "angry": 0.1, "neutral": 0.1,
              "surprised": 0.1, "disgusted": 0.05, "fearful": 0.05}
    bundle = make_bundle(classes, [values[label] for label in classes])
    install_bundle(monkeypatch, tmp_path, bundle)

    monkeypatch.setattr(
        "audio.feature_extraction.extract_features",
        lambda _audio: np.arange(89, dtype=np.float64),
    )
    result = traditional_ser.predict_acoustic(fixed_audio(), model="fake")

    assert isinstance(result, EmotionResult)
    assert result.available is True
    assert result.label == "happy"
    assert result.confidence == pytest.approx(0.4)
    assert result.quality == 1.0
    assert result.latency_ms >= 0.0
    assert np.array_equal(
        result.probabilities, [values[label] for label in DATASET_LABELS]
    )
    assert result.probabilities.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("feature_slice, expected", [((0, 78), 78), ((0, 89), 89)])
def test_feature_slice_is_applied(feature_slice, expected):
    bundle = make_bundle(feature_slice=feature_slice)
    probabilities = traditional_ser.probabilities_from_features(
        np.arange(89, dtype=np.float64), bundle
    )

    assert bundle["pipeline"].seen_shapes == [(1, expected)]
    assert probabilities.shape == (7,)


def test_missing_model_file_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(traditional_ser, "MODELS_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="traditional model bundle not found"):
        traditional_ser.load_bundle("absent")


def test_bundle_missing_class_is_rejected(monkeypatch, tmp_path):
    partial = [label for label in DATASET_LABELS if label != "fearful"]
    bundle = make_bundle(partial, np.full(len(partial), 1.0 / len(partial)))
    install_bundle(monkeypatch, tmp_path, bundle)

    with pytest.raises(ValueError, match="does not cover all seven labels"):
        traditional_ser.load_bundle("fake")


def test_non_normalised_probabilities_are_rejected(monkeypatch, tmp_path):
    probabilities = np.full(len(DATASET_LABELS), 0.5)
    bundle = make_bundle(probabilities=probabilities)
    install_bundle(monkeypatch, tmp_path, bundle)

    monkeypatch.setattr(
        "audio.feature_extraction.extract_features",
        lambda _audio: np.zeros(89, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="must sum to 1"):
        traditional_ser.predict_acoustic(fixed_audio(), model="fake")


def test_bundle_loaded_once(monkeypatch, tmp_path):
    calls = install_bundle(monkeypatch, tmp_path, make_bundle())
    monkeypatch.setattr(
        "audio.feature_extraction.extract_features",
        lambda _audio: np.zeros(89, dtype=np.float64),
    )

    traditional_ser.predict_acoustic(fixed_audio(), model="fake")
    traditional_ser.predict_acoustic(fixed_audio(), model="fake")

    assert calls["count"] == 1
    assert len(traditional_ser._BUNDLE_CACHE) == 1


def test_empty_waveform_raises(monkeypatch, tmp_path):
    install_bundle(monkeypatch, tmp_path, make_bundle())

    with pytest.raises(ValueError, match="empty waveform"):
        traditional_ser.predict_acoustic(
            AudioSample(waveform=np.array([], dtype=np.float32)), model="fake"
        )


def test_pipeline_acoustic_stage_uses_entry(monkeypatch):
    # The selected delivery backend is HuBERT Base + SVM (docs/baseline_results.md).
    from acoustic import hubert_ser
    import core.pipeline as pipeline_module

    sentinel = EmotionResult(None, "uncertain", 0.0, 0.0, available=False)
    monkeypatch.setattr(hubert_ser, "predict_acoustic", lambda _audio: sentinel)

    assert pipeline_module._acoustic_stage(fixed_audio()) is sentinel


def test_real_bundle_smoke():
    """End-to-end smoke on a real local model and audio file."""
    bundle = traditional_ser.bundle_path(traditional_ser.DEFAULT_MODEL)
    features_path = PROJECT_ROOT / "data/processed/features.npz"
    if not bundle.is_file() or not features_path.is_file():
        pytest.skip("local model bundle or features.npz unavailable (BLOCKED)")

    data = dict(np.load(features_path, allow_pickle=False))
    audio_path = PROJECT_ROOT / str(data["audio_path"][0])
    if not audio_path.is_file():
        pytest.skip(f"audio file unavailable (BLOCKED): {audio_path}")

    from audio.preprocessing import preprocess

    result = traditional_ser.predict_acoustic(preprocess(str(audio_path)))

    assert result.available is True
    assert result.probabilities.shape == (7,)
    assert np.isfinite(result.probabilities).all()
    assert (result.probabilities >= 0).all()
    assert result.probabilities.sum() == pytest.approx(1.0)
    assert result.label in DATASET_LABELS
    assert result.confidence == pytest.approx(result.probabilities.max())
    assert result.latency_ms >= 0.0
