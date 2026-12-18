"""Validation-only checkpoint selection, with explicit deterministic tie breakers."""

import json
import math
import os
import shutil
from pathlib import Path

from transformers import TrainerCallback


def selection_key(record, metric="macro_f1"):
    secondary = "accuracy" if metric == "macro_f1" else "macro_f1"
    values = (
        float(record[f"eval_{metric}"]),
        float(record[f"eval_{secondary}"]),
        -float(record["epoch"]),
        -int(record["step"]),
    )
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite validation selection metric")
    return values


def link_export(source, destination):
    """Independent directory entries, sharing immutable weight bytes when possible."""
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.is_file():
            try:
                os.link(item, destination / item.name)
            except OSError:
                shutil.copy2(item, destination / item.name)


class ValidationCheckpoints(TrainerCallback):
    """Save only the union of best Accuracy and best Macro-F1 checkpoints.

    Trainer owns evaluation cadence; this callback never reads test predictions.
    Old files are removed only inside the explicitly created checkpoint directory.
    """

    def __init__(self, output):
        self.output = Path(output).resolve()
        self.root = self.output / "selected_checkpoints"
        self.best = {}
        self.history = []
        self.trainer = None

    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_macro_f1" not in metrics:
            return control
        record = {**metrics, "epoch": float(state.epoch), "step": state.global_step}
        self.history.append(record)
        winners = [
            metric
            for metric in ("macro_f1", "accuracy")
            if metric not in self.best
            or selection_key(record, metric) > selection_key(self.best[metric], metric)
        ]
        if winners:
            checkpoint = self.root / f"checkpoint-{state.global_step}"
            checkpoint.mkdir(parents=True, exist_ok=False)
            self.trainer.save_model(str(checkpoint))
            for metric in winners:
                self.best[metric] = {**record, "checkpoint": str(checkpoint)}
            keep = {Path(item["checkpoint"]).resolve() for item in self.best.values()}
            for old in self.root.glob("checkpoint-*"):
                resolved = old.resolve()
                if resolved.parent != self.root.resolve():
                    raise ValueError(f"Refusing checkpoint cleanup outside run: {old}")
                if resolved not in keep:
                    shutil.rmtree(resolved)
        manifest = {
            "primary_metric": "macro_f1",
            "tie_break": ["accuracy", "earlier_epoch"],
            "best": self.best,
            "history": self.history,
        }
        temporary = self.output / "selection.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(self.output / "selection.json")
        return control
