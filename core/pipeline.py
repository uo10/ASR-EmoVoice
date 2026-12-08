"""End-to-end orchestration. Owner: A.

``process_audio`` runs one turn of the voice interaction:

    path -> preprocess -> acoustic branch
                       -> ASR -> text branch
         -> fixed fusion -> dialogue -> TTS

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

Member modules that are not implemented yet (B's ``predict_acoustic``, C's
``transcribe``, ``predict_text`` and ``synthesize``) are called through the
public contract. Their ``NotImplementedError`` is caught by the same degradation
path as any other failure, so the pipeline runs end to end with a mocked
acoustic and text branch and reports the real ones as unavailable until they
land.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Generic, TypeVar

from core.schemas import (
    UNCERTAIN_LABEL,
    ASRResult,
    AudioSample,
    EmotionResult,
    FusionResult,
    InteractionResult,
)
from fusion.static_fusion import fuse_emotions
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
    """Run the acoustic branch through the public contract."""
    from acoustic.traditional_ser import predict_acoustic

    return predict_acoustic(audio)


def _asr_stage(audio: AudioSample) -> ASRResult:
    """Run speech recognition through the public contract."""
    from semantic.asr import transcribe

    return transcribe(audio)


def _text_stage(text: str) -> EmotionResult:
    """Run the text branch through the public contract."""
    from semantic.text_emotion import predict_text

    return predict_text(text)


def _tts_stage(reply: str) -> str:
    """Synthesize the reply through the public contract."""
    from interaction.tts import synthesize

    return synthesize(reply)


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

    preprocess_outcome = _run_stage(
        "preprocess", lambda: _preprocess(path)
    )
    if not preprocess_outcome.ok or preprocess_outcome.value is None:
        return InteractionResult(
            asr=unavailable_asr(preprocess_outcome.latency_ms),
            acoustic=unavailable_emotion(preprocess_outcome.latency_ms),
            semantic=unavailable_emotion(preprocess_outcome.latency_ms),
            fusion=uncertain_fusion(),
            reply=UNREADABLE_AUDIO_REPLY,
            audio_path=None,
        )

    audio = preprocess_outcome.value
    if audio is None:
        return InteractionResult(
            asr=unavailable_asr(preprocess_outcome.latency_ms),
            acoustic=unavailable_emotion(preprocess_outcome.latency_ms),
            semantic=unavailable_emotion(preprocess_outcome.latency_ms),
            fusion=uncertain_fusion(),
            reply=UNREADABLE_AUDIO_REPLY,
            audio_path=None,
        )

    # Acoustic branch and ASR both consume the waveform and are independent.
    acoustic_outcome = _run_stage("acoustic", lambda: _acoustic_stage(audio))
    asr_outcome = _run_stage("asr", lambda: _asr_stage(audio))

    acoustic = (
        acoustic_outcome.value
        if acoustic_outcome.value is not None
        else unavailable_emotion(acoustic_outcome.latency_ms)
    )
    asr = (
        asr_outcome.value
        if asr_outcome.value is not None
        else unavailable_asr(asr_outcome.latency_ms)
    )

    # The text branch only runs on a real transcript. A failed ASR must not be
    # papered over with an empty or guessed string.
    transcript = (asr.text or "").strip()
    if asr.available and transcript:
        text_outcome = _run_stage("text", lambda: _text_stage(transcript))
        semantic = (
            text_outcome.value
            if text_outcome.value is not None
            else unavailable_emotion(text_outcome.latency_ms)
        )
    else:
        semantic = unavailable_emotion(asr.latency_ms)

    fusion = fuse_emotions(acoustic, semantic)

    if not transcript:
        reply = EMPTY_TRANSCRIPT_REPLY if asr.available else NO_TRANSCRIPT_REPLY
    else:
        reply = generate_reply(transcript, fusion, history)

    audio_path = None
    if reply:
        tts_outcome = _run_stage("tts", lambda: _tts_stage(reply))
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
