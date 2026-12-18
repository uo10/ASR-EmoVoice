"""Fine-tune an offline Chinese encoder on EmotionTalk's seven text emotion labels."""

import argparse
import json
import math
import random
import platform
import sys
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from semantic.training_data import LABELS, LABEL_TO_ID, read_splits, fingerprint
from semantic.emotion_checkpoints import ValidationCheckpoints, link_export
from scripts.download_text_emotion_weights import PROJECT_DIR, model_directory

CONFIG_DIR = PROJECT_DIR / "experiments/configs"
PROTOCOL = CONFIG_DIR / "semantic-macbert-20261211.json"


def collate(rows, *, tokenizer, max_length):
    batch = tokenizer(
        [row["text"] for row in rows],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
    batch["vote_distribution"] = torch.tensor(
        [row["vote_distribution"] for row in rows],
        dtype=torch.float32,
    )
    return batch


class EmotionTrainer(Trainer):
    def __init__(self, *args, soft_weight, **kwargs):
        super().__init__(*args, **kwargs)
        self.soft_weight = soft_weight
        # Our loss consumes Trainer's example count for the entire gradient accumulation window.
        self.model_accepts_loss_kwargs = True

    def evaluate(self, *args, **kwargs):
        # Extra half-epoch evaluations must not perturb dropout/shuffle RNG compared
        # with the original integer-epoch training trajectory.
        period = getattr(self, "evaluation_rng_period", None)
        if period and self.state.global_step % period:
            python_state, numpy_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng():
                    return super().evaluate(*args, **kwargs)
            finally:
                random.setstate(python_state)
                np.random.set_state(numpy_state)
        return super().evaluate(*args, **kwargs)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels")
        votes = inputs.pop("vote_distribution")
        outputs = model(**inputs)
        log_probs = F.log_softmax(outputs.logits.float(), dim=-1)
        losses = F.nll_loss(log_probs, labels, reduction="none")
        if model.training and self.soft_weight:
            soft_losses = -(votes * log_probs).sum(dim=-1)
            losses = torch.lerp(losses, soft_losses, self.soft_weight)
        if num_items_in_batch is None:
            loss = losses.mean()
        else:
            loss = losses.sum() / num_items_in_batch
            if self.args.average_tokens_across_devices:
                loss = loss * self.accelerator.num_processes
        return (loss, outputs) if return_outputs else loss


def compute_metrics(prediction):
    predicted = np.argmax(prediction.predictions, axis=-1)
    gold = prediction.label_ids
    return {
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(
            gold, predicted, labels=range(len(LABELS)), average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            gold,
            predicted,
            labels=range(len(LABELS)),
            average="weighted",
            zero_division=0,
        ),
    }


def parse_args(argv=None):
    presets = json.loads(
        (CONFIG_DIR / "text-training.json").read_text(encoding="utf-8")
    )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=presets, required=True)
    parser.add_argument(
        "--metadata", type=Path, default=PROJECT_DIR / "data/processed/metadata.csv"
    )
    parser.add_argument(
        "--text-tar", type=Path, default=PROJECT_DIR / "data/raw/EmotionTalk/Text.tar"
    )
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=protocol["seeds"][0])
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epochs", type=int, default=protocol["epochs"])
    args = parser.parse_args(argv)
    preset = presets[args.preset]
    args.model = preset["model"]
    args.eval_every = preset["eval_every"]
    args.batch_size = preset.get("batch_size", protocol["new_runs_micro_batch"])
    args.grad_accum = preset.get("grad_accum", protocol["new_runs_accumulation"])
    args.soft_weight = protocol["soft_weight"]
    args.max_length = protocol["max_length"]
    if args.learning_rate is None:
        args.learning_rate = preset["learning_rate"]
    if (
        args.epochs < 1
        or not math.isfinite(args.learning_rate)
        or args.learning_rate <= 0
    ):
        parser.error("epochs and learning rate must be positive and finite")
    return args


def train(args):
    pretrained = (args.model_dir or model_directory(args.model)).resolve()
    if not (pretrained / "config.json").is_file():
        raise FileNotFoundError(
            f"Missing {pretrained}. Run python -m scripts.download_text_emotion_weights --model {args.model}"
        )
    run_name = f"{args.preset}-s{args.seed}-lr{args.learning_rate:g}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    output = (
        args.output_dir or PROJECT_DIR / "experiments/results/text" / run_name
    ).resolve()
    splits = read_splits(args.metadata, args.text_tar)
    digest = fingerprint(splits)
    if digest != json.loads(PROTOCOL.read_text(encoding="utf-8"))["dataset_sha256"]:
        raise ValueError(f"EmotionTalk data differs from the study protocol: {digest}")
    counts = {name: len(rows) for name, rows in splits.items()}
    print(f"Dataset: {counts}\nRun directory: {output}", flush=True)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    config = AutoConfig.from_pretrained(
        pretrained,
        local_files_only=True,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id=LABEL_TO_ID,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained, config=config, local_files_only=True
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "arguments": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                },
                "dataset_sha256": digest,
                "pretrained": str(pretrained),
                "labels": LABELS,
                "command": sys.argv,
                "python": sys.executable,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "cpu",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    steps_per_epoch = math.ceil(
        math.ceil(len(splits["train"]) / args.batch_size) / args.grad_accum
    )
    half_steps = max(1, math.ceil(steps_per_epoch / 2))
    cadence = "steps" if args.eval_every == "half-epoch" else "epoch"
    training = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_ratio=0.1,
        weight_decay=0.01,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=args.seed,
        eval_strategy=cadence,
        eval_steps=half_steps if cadence == "steps" else None,
        save_strategy="no",
        logging_steps=25,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
    )
    trainer = EmotionTrainer(
        model=model,
        args=training,
        processing_class=tokenizer,
        soft_weight=args.soft_weight,
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        data_collator=partial(collate, tokenizer=tokenizer, max_length=args.max_length),
        compute_metrics=compute_metrics,
    )
    selector = ValidationCheckpoints(output)
    if args.eval_every == "half-epoch":
        trainer.evaluation_rng_period = steps_per_epoch
    selector.trainer = trainer
    trainer.add_callback(selector)
    trainer.train()
    best_dir = output / "best"
    link_export(selector.best["macro_f1"]["checkpoint"], best_dir)
    link_export(selector.best["accuracy"]["checkpoint"], output / "best_accuracy")
    print(f"Validation Macro-F1 export: {best_dir}")
    return best_dir


if __name__ == "__main__":
    train(parse_args())
