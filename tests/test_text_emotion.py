import numpy as np

from semantic.text_emotion import predict_text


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


def test_tags_only_transcript_does_not_load_model(monkeypatch, tmp_path):
    monkeypatch.setenv("EMOVOICE_TEXT_EMOTION_MODEL_DIR", str(tmp_path / "missing"))

    result = predict_text("[laughing] [crying]")

    assert not result.available
    assert result.label == "uncertain"
    assert result.probabilities is None
    assert result.confidence == 0.0
