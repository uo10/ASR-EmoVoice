"""Single-segment ASR contract without model weights or audio devices."""

import math
from unittest.mock import Mock

import numpy as np
import pytest

from core.schemas import ASRResult, AudioSample, DATASET_LABELS
from semantic import asr, qwen_asr


@pytest.fixture
def audio():
    return AudioSample(np.ones(1600, dtype=np.float32))


@pytest.fixture
def loader(monkeypatch):
    asr._default_backend.cache_clear()
    factory = Mock()
    monkeypatch.setattr(qwen_asr, "QwenASR", factory)
    monkeypatch.delenv("EMOVOICE_ASR_MODEL_DIR", raising=False)
    yield factory
    asr._default_backend.cache_clear()


@pytest.mark.parametrize(("raw", "expected"), [
    ("[laughing] <|zh|> 你好 [happy]", "你好"),
    ("<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好！", "你好！"),
    ("<asr_text>请看[第一章]，happy。", "请看[第一章]，happy。"),
    (" [over]你好[/over]  [crying] 世界 ", "你好 世界"),
    ("[SOBBING] <|en|> [sad]", ""),
    ("   ", ""),
    ("", ""),
    (None, ""),
])
def test_transcribe_contract(audio, raw, expected):
    backend = Mock()
    backend.recognize.return_value = raw
    result = asr.transcribe(audio, backend=backend)
    backend.recognize.assert_called_once_with(audio)
    assert isinstance(result, ASRResult)
    assert result.text == expected
    assert result.available is bool(expected)
    assert math.isfinite(result.latency_ms) and result.latency_ms >= 0


@pytest.mark.parametrize("label", DATASET_LABELS)
def test_emotion_tags_are_not_transcript_content(label):
    assert asr.clean_transcript(f"[{label.upper()}]你好[{label}]") == "你好"


def test_empty_input_skips_model_load(loader):
    result = asr.transcribe(AudioSample(np.array([], dtype=np.float32)))
    assert result == ASRResult(text="", available=False)
    loader.assert_not_called()


@pytest.mark.parametrize("failure", ["load", "recognize"])
def test_backend_failure_retains_elapsed_time(audio, loader, monkeypatch, failure):
    operation = loader if failure == "load" else loader.return_value.recognize
    operation.side_effect = RuntimeError("backend unavailable")
    monkeypatch.setattr(asr, "perf_counter", iter([1.0, 1.025]).__next__)
    result = asr.transcribe(audio)
    operation.assert_called_once()
    assert result.text == "" and not result.available
    assert result.latency_ms == pytest.approx(25)


def test_default_model_loaded_once_but_each_segment_decoded(audio, loader, monkeypatch, tmp_path):
    monkeypatch.setenv("EMOVOICE_ASR_MODEL_DIR", str(tmp_path))
    loader.return_value.recognize.side_effect = ["第一段", "第二段"]
    assert asr.transcribe(audio).text == "第一段"
    assert asr.transcribe(audio).text == "第二段"
    loader.assert_called_once_with(tmp_path.resolve())
