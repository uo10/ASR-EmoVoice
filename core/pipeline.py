"""End-to-end orchestration. Owner: A.

``process_audio`` runs one turn of the voice interaction:

    path -> preprocess -> acoustic branch
                       -> ASR -> text branch
         -> configured fusion and rejection -> dialogue -> TTS

Design rules from ``docs/architecture.md``:

- Every stage is timed independently and its latency is recorded on the result.
- A failing stage degrades instead of raising. A failed branch becomes an
  unavailable ``EmotionResult`` (``available=False``, ``probabilities=None``,
  ``label="uncertain"``, ``confidence=0``); a failed ASR never lets the text
  branch or the LLM guess what the user said.
- Nothing is fabricated. If both emotion branches fail, fusion returns an
  uncertain result and the reply states the failure.
- Session history is passed in by the caller and never stored at module level,
  so two sessions cannot leak into each other.

File input and reviewed desktop turns share process_turn. The desktop worker
owns optional playback so a reviewed turn never runs ASR or TTS twice.
"""

from __future__ import annotations

import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable, Generic, TypeVar

import yaml

from core.schemas import (
    UNCERTAIN_LABEL,
    ASRResult,
    AudioSample,
    EmotionResult,
    FusionResult,
    InteractionResult,
)
from fusion import adaptive_fusion, static_fusion
from fusion.conflict_detection import mark_uncertain, should_reject
from interaction.dialogue import EMPTY_TRANSCRIPT_REPLY, generate_reply

T = TypeVar("T")

# Reply shown when audio cannot be read at all.
UNREADABLE_AUDIO_REPLY = "音频无法读取或格式不受支持，请重新录制。"

# Reply shown when the transcript is unavailable, so the system never guesses.
NO_TRANSCRIPT_REPLY = "没有获取到转写文本，请重新录制。"


@dataclass
class StageOutcome(Generic[T]):
    """Result of one guarded stage call.

    ``value`` is ``None`` exactly when ``ok`` is False, but the generic
    parameter keeps the payload type visible to type checkers at the call site.
    """

    value: T | None
    latency_ms: float
    ok: bool
    error: str | None = None


def _run_stage(name: str, func: Callable[[], T]) -> StageOutcome[T]:
    """Call ``func``, capturing latency and turning any failure into a status.

    ``NotImplementedError`` from a member module is reported the same way as a
    runtime failure: the stage did not produce a value, so the caller must
    degrade rather than pretend it succeeded.
    """
    start = time.perf_counter()
    try:
        value = func()
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000.0
        return StageOutcome[T](
            value=None,
            latency_ms=elapsed,
            ok=False,
            error=f"{name}: {type(exc).__name__}: {exc}",
        )
    elapsed = (time.perf_counter() - start) * 1000.0
    return StageOutcome[T](value=value, latency_ms=elapsed, ok=True)


def unavailable_emotion(latency_ms: float = 0.0, quality: float = 0.0) -> EmotionResult:
    """Build the contract's unavailable emotion result."""
    return EmotionResult(
        probabilities=None,
        label=UNCERTAIN_LABEL,
        confidence=0.0,
        latency_ms=latency_ms,
        available=False,
        quality=quality,
    )


def unavailable_asr(latency_ms: float = 0.0) -> ASRResult:
    """Build the contract's unavailable ASR result."""
    return ASRResult(text="", latency_ms=latency_ms, available=False)


def uncertain_fusion() -> FusionResult:
    """Build the contract's both-branches-failed fusion result."""
    return FusionResult(
        probabilities=None,
        label=UNCERTAIN_LABEL,
        confidence=0.0,
        acoustic_weight=0.0,
        text_weight=0.0,
        conflict_score=0.0,
        is_uncertain=True,
    )


def _acoustic_stage(audio: AudioSample) -> EmotionResult:
    """Run the acoustic branch through the selected delivery backend.

    B selected frozen HuBERT Base + SVM (docs/baseline_results.md); the
    exported bundle and encoder are loaded lazily inside ``acoustic.hubert_ser``.
    A missing bundle or encoder raises and ``_run_stage`` degrades the branch.
    """
    from acoustic.hubert_ser import predict_acoustic

    return predict_acoustic(audio)


def _asr_stage(audio: AudioSample) -> ASRResult:
    """Run speech recognition through the public contract."""
    from semantic.asr import transcribe

    return transcribe(audio)


def _text_stage(text: str) -> EmotionResult:
    """Run the text branch through the public contract."""
    from semantic.text_emotion import predict_text

    return predict_text(text)


def _tts_stage(reply: str, emotion: str | None) -> str:
    """Synthesize the reply through the public contract."""
    from interaction.tts import synthesize

    return synthesize(reply, emotion=emotion)


def process_audio(path: str, history: list | None = None) -> InteractionResult:
    """Run one full turn and return a unified result.

    Args:
        path: Path to an audio file.
        history: Earlier turns for this session only. Never stored globally.

    Returns:
        An ``InteractionResult``. No stage failure raises: unreadable audio
        yields unavailable branches with an explanatory reply, a failed ASR
        yields an unavailable text branch, and a failed TTS yields
        ``audio_path=None`` while keeping the text reply.
    """
    if not isinstance(path, str) or not path.strip():
        return InteractionResult(
            asr=unavailable_asr(),
            acoustic=unavailable_emotion(),
            semantic=unavailable_emotion(),
            fusion=uncertain_fusion(),
            reply=UNREADABLE_AUDIO_REPLY,
            audio_path=None,
        )

    preprocess_outcome = _run_stage("preprocess", lambda: _preprocess(path))
    if not preprocess_outcome.ok or preprocess_outcome.value is None:
        return InteractionResult(
            asr=unavailable_asr(preprocess_outcome.latency_ms),
            acoustic=unavailable_emotion(preprocess_outcome.latency_ms),
            semantic=unavailable_emotion(preprocess_outcome.latency_ms),
            fusion=uncertain_fusion(),
            reply=UNREADABLE_AUDIO_REPLY,
            audio_path=None,
        )

    return process_turn(preprocess_outcome.value, history, synthesize=True)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


def _fuse(acoustic: EmotionResult, semantic: EmotionResult) -> FusionResult:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["fusion"]
    mode = config.get("mode", "fixed")
    if mode == "adaptive":
        result = adaptive_fusion.fuse_emotions(
            acoustic, semantic, epsilon=config["epsilon"]
        )
    elif mode == "fixed":
        result = static_fusion.fuse_emotions(
            acoustic, semantic, alpha=config["fixed_acoustic_weight"]
        )
    else:
        raise ValueError(f"Unknown fusion mode: {mode}")
    if should_reject(
        result,
        confidence_threshold=config.get("rejection_threshold"),
        conflict_threshold=config.get("conflict_threshold"),
    ):
        return mark_uncertain(result)
    return result


def process_turn(
    audio: AudioSample | None,
    history: list | None = None,
    *,
    reviewed_text: str | None = None,
    synthesize: bool = False,
    on_analysis: Callable[[EmotionResult, EmotionResult, FusionResult], None]
    | None = None,
    cancelled: Event | None = None,
    timings_ms: dict[str, float] | None = None,
    reply_fn: Callable[[str, FusionResult, list | None], str] | None = None,
) -> InteractionResult:
    """Run a preprocessed or reviewed turn. Even an empty correction overrides ASR."""

    def check_cancelled():
        if cancelled is not None and cancelled.is_set():
            raise CancelledError()

    check_cancelled()
    acoustic = unavailable_emotion()
    if audio is not None:
        outcome = _run_stage("acoustic", lambda: _acoustic_stage(audio))
        if timings_ms is not None:
            timings_ms["acoustic"] = outcome.latency_ms
        acoustic = outcome.value or unavailable_emotion(outcome.latency_ms)
    check_cancelled()
    if reviewed_text is not None:
        asr = ASRResult(text=reviewed_text)
    elif audio is not None:
        recognition = _run_stage("asr", lambda: _asr_stage(audio))
        if timings_ms is not None:
            timings_ms["asr"] = recognition.latency_ms
        asr = recognition.value or unavailable_asr(recognition.latency_ms)
    else:
        asr = unavailable_asr()

    check_cancelled()
    # The text branch only runs on a real transcript. A failed ASR must not be
    # papered over with an empty or guessed string.
    transcript = (asr.text or "").strip() if asr.available else ""
    if transcript:
        text_outcome = _run_stage("text", lambda: _text_stage(transcript))
        if timings_ms is not None:
            timings_ms["semantic"] = text_outcome.latency_ms
        semantic = (
            text_outcome.value
            if text_outcome.value is not None
            else unavailable_emotion(text_outcome.latency_ms)
        )
    else:
        semantic = unavailable_emotion(asr.latency_ms)

    check_cancelled()
    started = time.perf_counter()
    fusion = _fuse(acoustic, semantic)
    if timings_ms is not None:
        timings_ms["fusion"] = (time.perf_counter() - started) * 1000
    if on_analysis is not None:
        on_analysis(acoustic, semantic, fusion)
    check_cancelled()

    if not transcript:
        reply = EMPTY_TRANSCRIPT_REPLY if asr.available else NO_TRANSCRIPT_REPLY
    else:
        started = time.perf_counter()
        reply = (reply_fn or generate_reply)(transcript, fusion, history)
        if timings_ms is not None:
            timings_ms["dialogue"] = (time.perf_counter() - started) * 1000

    audio_path = None
    check_cancelled()
    if synthesize and reply:
        emotion = None if fusion.is_uncertain else fusion.label
        tts_outcome = _run_stage("tts", lambda: _tts_stage(reply, emotion))
        if timings_ms is not None:
            timings_ms["tts"] = tts_outcome.latency_ms
        if tts_outcome.value:
            audio_path = tts_outcome.value

    return InteractionResult(
        asr=asr,
        acoustic=acoustic,
        semantic=semantic,
        fusion=fusion,
        reply=reply,
        audio_path=audio_path,
    )


def _preprocess(path: str) -> AudioSample:
    """Load and normalize audio through the public contract."""
    from audio.preprocessing import preprocess

    return preprocess(path)
