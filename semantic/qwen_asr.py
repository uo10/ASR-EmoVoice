"""Local Qwen3-ASR adapter using the Transformers backend."""

from pathlib import Path

from core.schemas import AudioSample


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen3-ASR-0.6B"


class QwenASR:
    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        *,
        device: str | None = None,
        batch_size: int = 1,
    ):
        model_dir = model_dir.expanduser().resolve()
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing config.json in Qwen3-ASR model directory {model_dir}"
            )

        import torch
        from qwen_asr import Qwen3ASRModel

        target = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        dtype = torch.float32
        if target.type == "cuda":
            with torch.cuda.device(target):
                dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )

        # Transformers loads either a single weights file or a sharded checkpoint.
        self._model = Qwen3ASRModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            dtype=dtype,
            device_map=str(target),
            max_inference_batch_size=batch_size,
            max_new_tokens=512,
        )

    def recognize(self, audio: AudioSample) -> str:
        results = self._model.transcribe(
            audio=(audio.waveform, audio.sample_rate), language=None
        )
        return results[0].text if results else ""

    def recognize_batch(self, samples: list[AudioSample]) -> list[str]:
        if not samples:
            return []
        results = self._model.transcribe(
            audio=[(s.waveform, s.sample_rate) for s in samples], language=None
        )
        if len(results) != len(samples):
            raise ValueError("Expected one transcript per audio sample")
        return [result.text for result in results]
