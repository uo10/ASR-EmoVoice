"""Load a local single-turn MacBERT emotion checkpoint for inference."""

from pathlib import Path

from core.schemas import DATASET_LABELS, NUM_CLASSES


DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "macbert-base-emotion"
)
MAX_INPUT_TOKENS = 128


class MacBERTEmotion:
    def __init__(
        self, model_dir: Path = DEFAULT_MODEL_DIR, *, device: str | None = None
    ):
        model_dir = model_dir.expanduser().resolve()
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"MacBERT 情绪模型目录缺少 config.json：{model_dir}"
            )

        import torch
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        if getattr(config, "dialogue_context", None):
            raise ValueError(
                "此 MacBERT 检查点需要对话上下文，请使用单句情绪分类检查点。"
            )
        labels_by_id = config.id2label
        if labels_by_id.keys() != set(range(NUM_CLASSES)) or set(
            labels_by_id.values()
        ) != set(DATASET_LABELS):
            raise ValueError(
                f"MacBERT 检查点的 id2label 与仓库七类标签不匹配：{labels_by_id}"
            )

        self._labels = tuple(labels_by_id[index] for index in range(NUM_CLASSES))
        self._device = torch.device(
            device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self._torch = torch
        self._use_bf16 = False
        if self._device.type == "cuda":
            with torch.cuda.device(self._device):
                self._use_bf16 = torch.cuda.is_bf16_supported()

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_dir, local_files_only=True
        )
        model, loading_info = AutoModelForSequenceClassification.from_pretrained(
            model_dir, config=config, local_files_only=True, output_loading_info=True
        )
        if loading_info["missing_keys"]:
            raise ValueError(f"MacBERT 检查点缺少权重：{loading_info['missing_keys']}")
        self._model = model.to(self._device).eval()

    def score(self, text: str) -> dict[str, float]:
        return self.score_batch([text])[0]

    def score_batch(self, texts: list[str]) -> list[dict[str, float]]:
        """Run one dynamically padded batch in checkpoint label order."""
        if not texts:
            return []
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
            return_tensors="pt",
        ).to(self._device)
        torch = self._torch
        with (
            torch.inference_mode(),
            torch.autocast(
                self._device.type, dtype=torch.bfloat16, enabled=self._use_bf16
            ),
        ):
            logits = self._model(**inputs).logits
            probabilities = logits.float().softmax(dim=-1).tolist()
        return [dict(zip(self._labels, row, strict=True)) for row in probabilities]
