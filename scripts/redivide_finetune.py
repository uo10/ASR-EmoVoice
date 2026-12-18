"""emotion2vec+ fine-tuning on both 9:1 protocols. Owner: B.

Training recipe (fixed, no early stopping, no validation split, no class weights)
    * 3 epochs, batch size 1
    * AdamW, lr 1e-5
    * only the last two transformer blocks and the new 7-class head are trainable
    * the frozen prefix (feature extractor + blocks 0..5 + final LayerNorm) runs
      under torch.no_grad, which keeps the 6 GB GPU within budget

The native 9-label head is replaced by ``Linear(1024, 7)`` in DATASET_LABELS
order, so the probability columns keep the shared contract.

Outputs
    experiments/results/redivide/finetune/<protocol>/metrics.json
    experiments/results/redivide/finetune/<protocol>/confusion.png
    experiments/results/redivide/finetune/<protocol>/predictions.csv
    experiments/results/redivide/finetune/<protocol>/finetuned.pt
    experiments/results/redivide/finetune/summary.json

Usage
    python scripts/redivide_finetune.py --limit 200 --protocols random_9to1   # smoke
    python scripts/redivide_finetune.py                                       # full
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.schemas import DATASET_LABELS

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
SPLIT_DIR = PROJECT_ROOT / "experiments/results/redivide/splits"
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide/finetune"
MODEL_DIR = PROJECT_ROOT / "models/emotion2vec_plus_large"

EMBED_DIM = 1024
NUM_EXTRA_TOKENS = 10  # must match cfg.modalities.audio.num_extra_tokens; checked at load
UNFREEZE_BLOCKS = 2
EPOCHS = 3
LEARNING_RATE = 1e-5
SEED = 42

COLUMNS = [
    "sample_id", "split", "y_true", "available",
    *[f"p_{label}" for label in DATASET_LABELS],
    "pred_label", "latency_ms", "quality",
]

LABEL_TO_INDEX = {label: index for index, label in enumerate(DATASET_LABELS)}


def read_split(protocol: str) -> dict[str, list[str]]:
    path = SPLIT_DIR / f"{protocol}.csv"
    parts = {"train": [], "test": []}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            parts[row["split"]].append(row["sample_id"])
    return parts


def check_extra_tokens(model) -> None:
    """Fail loudly when the checkpoint disagrees with ``NUM_EXTRA_TOKENS``.

    ``forward_logits`` slices the leading extra tokens off before pooling, so a
    silent config change would shift every pooled embedding.
    """
    cfg = getattr(model, "cfg", None)
    modalities = getattr(cfg, "modalities", None) if cfg is not None else None
    audio = getattr(modalities, "audio", None)
    if audio is None and isinstance(modalities, dict):
        audio = modalities.get("audio")
    configured = getattr(audio, "num_extra_tokens", None)
    if configured is None and isinstance(audio, dict):
        configured = audio.get("num_extra_tokens")
    if configured is None:
        return
    if int(configured) != NUM_EXTRA_TOKENS:
        raise ValueError(
            f"model config uses num_extra_tokens={int(configured)} but this script "
            f"assumes {NUM_EXTRA_TOKENS}; update NUM_EXTRA_TOKENS before training"
        )


def build_model():
    """Load emotion2vec+ and prepare the trainable head and blocks."""
    import torch
    from funasr import AutoModel

    auto = AutoModel(model=str(MODEL_DIR), disable_update=True)
    model = auto.model
    device = next(model.parameters()).device
    check_extra_tokens(model)

    # Replace the native 9-class head with a fresh 7-class head.
    model.proj = torch.nn.Linear(EMBED_DIM, len(DATASET_LABELS)).to(device)

    for parameter in model.parameters():
        parameter.requires_grad = False
    for block in list(model.blocks)[-UNFREEZE_BLOCKS:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    model.proj.weight.requires_grad = True
    model.proj.bias.requires_grad = True
    model.train()
    return model, device


def block_bias(alibi_bias, alibi_scale, index):
    if alibi_bias is None or alibi_scale is None:
        return alibi_bias
    scale = alibi_scale[index] if alibi_scale.size(0) > 1 else alibi_scale.squeeze(0)
    return alibi_bias * scale.type_as(alibi_bias)


def forward_logits(model, waveform):
    """Utterance-level logits for one 16 kHz waveform of shape ``(1, T)``."""
    import torch
    import torch.nn.functional as functional

    blocks = list(model.blocks)
    split = len(blocks) - UNFREEZE_BLOCKS

    with torch.no_grad():
        source = waveform
        if model.cfg.normalize:
            source = functional.layer_norm(source, source.shape)
        out = model.modality_encoders["AUDIO"](
            source, None, False, False, 1, None, None
        )
        x = out["x"]
        padding_mask = out["padding_mask"]
        alibi_bias = out.get("alibi_bias")
        alibi_scale = out.get("alibi_scale")
        if model.dropout_input is not None:
            x = model.dropout_input(x)
        for index in range(split):
            x, _ = blocks[index](
                x,
                padding_mask=padding_mask,
                alibi_bias=block_bias(alibi_bias, alibi_scale, index),
            )
    x = x.detach()

    for index in range(split, len(blocks)):
        x, _ = blocks[index](
            x,
            padding_mask=padding_mask,
            alibi_bias=block_bias(alibi_bias, alibi_scale, index),
        )

    if model.norm is not None:
        x = model.norm(x)
    x = x[:, NUM_EXTRA_TOKENS:]
    return model.proj(x.mean(dim=1))


def load_waveform(path: str, device):
    import torch

    from audio.preprocessing import preprocess

    sample = preprocess(str(PROJECT_ROOT / path))
    waveform = torch.from_numpy(sample.waveform).to(device).view(1, -1)
    return waveform


def train(model, device, train_ids, id_to_path, id_to_label, epochs, limit, protocol):
    import torch
    import torch.nn.functional as functional

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
    trainable_count = sum(p.numel() for p in trainable)
    print(
        f"[{protocol}] trainable params {trainable_count / 1e6:.2f}M | "
        f"train {len(train_ids)} samples | {epochs} epochs",
        flush=True,
    )

    history = []
    skipped = 0
    for epoch in range(1, epochs + 1):
        order = list(train_ids)
        random.Random(SEED + epoch).shuffle(order)
        if limit:
            order = order[:limit]

        model.train()
        running = 0.0
        count = 0
        started = time.time()
        for position, sid in enumerate(order, 1):
            target = torch.tensor([LABEL_TO_INDEX[id_to_label[sid]]], device=device)
            try:
                waveform = load_waveform(id_to_path[sid], device)
            except (ValueError, FileNotFoundError) as exc:
                skipped += 1
                print(f"  skip {sid}: {exc}", flush=True)
                continue
            logits = forward_logits(model, waveform)
            loss = functional.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running += float(loss.detach())
            count += 1
            if position % 100 == 0 or position == len(order):
                elapsed = time.time() - started
                print(
                    f"  epoch {epoch} | {position}/{len(order)} | "
                    f"loss {running / count:.4f} | {position / elapsed:.2f} it/s | "
                    f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
                    flush=True,
                )
        mean_loss = running / max(count, 1)
        history.append({
            "epoch": epoch,
            "train_loss": mean_loss,
            "steps": count,
            "seconds": round(time.time() - started, 1),
        })
        print(f"[{protocol}] epoch {epoch} mean loss {mean_loss:.4f}", flush=True)

    return history, trainable_count, skipped


def evaluate(model, device, test_ids, id_to_path, id_to_label):
    import torch

    model.eval()
    rows = []
    started = time.time()
    with torch.no_grad():
        for position, sid in enumerate(test_ids, 1):
            begin = time.perf_counter()
            waveform = load_waveform(id_to_path[sid], device)
            probabilities = torch.softmax(forward_logits(model, waveform), dim=-1)[0]
            latency_ms = (time.perf_counter() - begin) * 1000.0
            values = probabilities.cpu().tolist()
            rows.append({
                "sample_id": sid,
                "y_true": id_to_label[sid],
                "probabilities": values,
                "pred_label": DATASET_LABELS[int(np.argmax(values))],
                "latency_ms": latency_ms,
                "quality": float(max(values)),
            })
            if position % 100 == 0 or position == len(test_ids):
                elapsed = time.time() - started
                print(f"  eval {position}/{len(test_ids)} | {position / elapsed:.2f} samples/s", flush=True)
    return rows


def compute_metrics(rows):
    from sklearn.metrics import confusion_matrix, f1_score

    labels = list(DATASET_LABELS)
    y_true = np.array([row["y_true"] for row in rows])
    y_pred = np.array([row["pred_label"] for row in rows])
    f1 = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    recalls = {}
    for label in labels:
        support = int((y_true == label).sum())
        correct = int(((y_true == label) & (y_pred == label)).sum())
        recalls[label] = float(correct / support) if support else 0.0
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class_f1": {label: float(score) for label, score in zip(labels, f1)},
        "per_class_recall": recalls,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion(metrics, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(DATASET_LABELS)
    matrix = np.asarray(metrics["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = matrix[row, col]
            ax.text(col, row, str(value), ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_predictions(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([
                row["sample_id"], "test", row["y_true"], "True",
                *[f"{value:.6f}" for value in row["probabilities"]],
                row["pred_label"], f"{row['latency_ms']:.3f}", f"{row['quality']:.6f}",
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description="emotion2vec+ fine-tuning on both protocols")
    parser.add_argument("--protocols", nargs="+", default=["random_9to1", "strict_9to1"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--limit", type=int, default=0, help="cap steps per epoch (smoke runs)")
    args = parser.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    ids = data["sample_id"].astype(str)
    id_to_path = {sid: path for sid, path in zip(ids, data["audio_path"].astype(str))}
    id_to_label = {sid: label for sid, label in zip(ids, data["emotion"].astype(str))}

    out_root = OUT_DIR if not args.limit else OUT_DIR / "smoke"
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for protocol in args.protocols:
        parts = read_split(protocol)
        train_ids = sorted(parts["train"])
        test_ids = sorted(parts["test"])
        out_dir = out_root / protocol
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{protocol}] train {len(train_ids)} | test {len(test_ids)}", flush=True)
        model, device = build_model()
        history, trainable_count, skipped = train(
            model, device, train_ids, id_to_path, id_to_label, args.epochs, args.limit, protocol
        )

        rows = evaluate(model, device, test_ids, id_to_path, id_to_label)
        metrics = compute_metrics(rows)
        report = {
            "protocol": protocol,
            "model": "emotion2vec_plus_large fine-tuned",
            "recipe": {
                "epochs": args.epochs,
                "batch_size": 1,
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "unfrozen": f"blocks[-{UNFREEZE_BLOCKS}:] + proj",
                "trainable_parameters": trainable_count,
                "class_weights": None,
                "validation_split": None,
            },
            "train_size": len(train_ids),
            "test_size": len(test_ids),
            "skipped": skipped,
            "history": history,
            "metrics": metrics,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_predictions(out_dir / "predictions.csv", rows)
        save_confusion(metrics, f"{protocol} | emotion2vec+ finetune", out_dir / "confusion.png")

        unfrozen_blocks = list(
            range(len(model.blocks) - UNFREEZE_BLOCKS, len(model.blocks))
        )
        trainable_state = {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
            if any(name.startswith(f"blocks.{index}.") for index in unfrozen_blocks)
            or name.startswith("proj.")
        }
        torch.save(trainable_state, out_dir / "finetuned.pt")

        summary.append({
            "protocol": protocol,
            "model": "emotion2vec_plus_large_finetune",
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "train_loss_last_epoch": history[-1]["train_loss"],
        })
        print(
            f"[{protocol}] Acc {metrics['accuracy']:.4f} | "
            f"Macro-F1 {metrics['macro_f1']:.4f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
