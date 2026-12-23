"""Turn successive 16 kHz mono blocks into complete speech segments."""

from pathlib import Path

import numpy as np

from audio.preprocessing import TARGET_SAMPLE_RATE
from core.schemas import AudioSample


DEFAULT_VAD_DIR = Path(__file__).resolve().parents[1] / "models" / "fsmn-vad"
VAD_CHUNK_MS = 200
VAD_CHUNK_SAMPLES = TARGET_SAMPLE_RATE * VAD_CHUNK_MS // 1000
END_SILENCE_MS = 600
# FSMN-VAD can report a speech start from an earlier chunk.
LOOKBACK_SAMPLES = 2 * TARGET_SAMPLE_RATE


class FsmnSpeechSegmenter:
    def __init__(self, model):
        self._model = model
        self._reset()

    @classmethod
    def from_directory(cls, model_dir: Path = DEFAULT_VAD_DIR) -> "FsmnSpeechSegmenter":
        model_dir = model_dir.expanduser().resolve()
        for name in ("model.pt", "config.yaml", "configuration.json", "am.mvn"):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"FSMN-VAD 模型目录缺少 {name}：{model_dir}")

        from funasr import AutoModel

        model = AutoModel(
            model=str(model_dir),
            device="cpu",
            ncpu=4,
            disable_update=True,
            disable_pbar=True,
            trust_remote_code=False,
            log_level="ERROR",
        )
        return cls(model)

    def _reset(self) -> None:
        self._cache: dict = {}
        self._pending = np.empty(0, dtype=np.float32)
        self._history = np.empty(0, dtype=np.float32)
        self._history_start = 0
        self._speech_start: int | None = None
        self._last_end = 0

    def feed(self, waveform: np.ndarray) -> list[AudioSample]:
        """Accept the next block and return any segments completed by the VAD."""
        samples = np.concatenate((self._pending, waveform))
        full = len(samples) // VAD_CHUNK_SAMPLES * VAD_CHUNK_SAMPLES
        completed = []
        for start in range(0, full, VAD_CHUNK_SAMPLES):
            chunk = samples[start : start + VAD_CHUNK_SAMPLES]
            completed.extend(self._consume(chunk, chunk))
        self._pending = samples[full:].copy()
        return completed

    def preview(self) -> AudioSample | None:
        """Snapshot active speech without consuming frames or committing text."""
        if self._speech_start is None:
            return None
        offset = self._speech_start - self._history_start
        return AudioSample(self._history[offset:].copy(), TARGET_SAMPLE_RATE)

    def finish(self) -> list[AudioSample]:
        """Flush the VAD when recording stops, then reset for the next stream."""
        if self._history.size == 0 and self._pending.size == 0:
            return []
        # A whole final block flushes the cached frames. Only real recorded
        # samples are kept in history and can be returned for transcription.
        final_chunk = np.pad(self._pending, (0, VAD_CHUNK_SAMPLES - self._pending.size))
        completed = self._consume(final_chunk, self._pending, final=True)
        self._reset()
        return completed

    def _consume(
        self, chunk: np.ndarray, recorded: np.ndarray, *, final: bool = False
    ) -> list[AudioSample]:
        self._history = np.concatenate((self._history, recorded))
        available_end = self._history_start + self._history.size
        results = self._model.generate(
            input=chunk,
            fs=TARGET_SAMPLE_RATE,
            cache=self._cache,
            chunk_size=VAD_CHUNK_MS,
            max_end_silence_time=END_SILENCE_MS,
            dynamic_silence=False,
            is_streaming_input=True,
            is_final=final,
            batch_size=1,
        )

        completed = []
        for result in results:
            for start_ms, end_ms in result.get("value", ()):
                if start_ms >= 0 and self._speech_start is None:
                    start = int(start_ms) * TARGET_SAMPLE_RATE // 1000
                    self._speech_start = min(
                        max(start, self._history_start, self._last_end), available_end
                    )
                if end_ms >= 0 and self._speech_start is not None:
                    end = int(end_ms) * TARGET_SAMPLE_RATE // 1000
                    self._complete(min(end, available_end), completed)

        if final and self._speech_start is not None:
            self._complete(available_end, completed)

        keep_from = max(self._history_start, available_end - LOOKBACK_SAMPLES)
        if self._speech_start is not None:
            keep_from = min(keep_from, self._speech_start)
        self._history = self._history[keep_from - self._history_start :]
        self._history_start = keep_from
        return completed

    def _complete(self, end: int, completed: list[AudioSample]) -> None:
        start = self._speech_start
        assert start is not None
        if end > start:
            waveform = self._history[start - self._history_start : end - self._history_start]
            completed.append(AudioSample(waveform.copy(), TARGET_SAMPLE_RATE))
            self._last_end = end
        self._speech_start = None
