"""Frozen HuBERT Base utterance features. Owner: B.

Downloaded once into ``models/hubert_base_ls960`` (``facebook/hubert-base-ls960``)
and used frozen: mean-pooled last hidden state over the attention mask, one
768-dim vector per utterance at 16 kHz mono.

Utterances are encoded one at a time: batched inference needs padding, and a
padded batch of long clips exceeds this laptop GPU's 6 GB (the allocator then
thrashes and throughput collapses). Per-utterance encoding costs ~20-60 ms.

Output
    data/processed/hubert_base_features.npz  (X float32 [N, 768], sample_id)

Usage
    python scripts/hubert_extract_features.py --limit 200   # smoke
    python scripts/hubert_extract_features.py               # full
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FEATURES_PATH = PROJECT_ROOT / "data/processed/features.npz"
OUT_PATH = PROJECT_ROOT / "data/processed/hubert_base_features.npz"
LOCAL_DIR = PROJECT_ROOT / "models/hubert_base_ls960"
HF_NAME = "facebook/hubert-base-ls960"


def load_model(name: str, local_dir: Path, device: str):
    from transformers import HubertModel

    if (local_dir / "config.json").exists():
        model = HubertModel.from_pretrained(str(local_dir))
    else:
        model = HubertModel.from_pretrained(name)
        local_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(local_dir))
    return model.to(device).eval()


def encode(model, waveform, device):
    """Mean-pooled last hidden state for one utterance."""
    import torch

    source = torch.from_numpy(waveform).to(device).view(1, -1)
    hidden = model(input_values=source).last_hidden_state
    return hidden.mean(dim=1)[0].float().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen HuBERT Base features")
    parser.add_argument("--model", default=HF_NAME)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import torch

    from audio.preprocessing import preprocess

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, LOCAL_DIR, device)
    print(f"device {device}", flush=True)

    data = dict(np.load(FEATURES_PATH, allow_pickle=False))
    ids = data["sample_id"].astype(str)
    paths = data["audio_path"].astype(str)
    if args.limit:
        ids, paths = ids[: args.limit], paths[: args.limit]

    features = np.zeros((len(ids), 768), dtype=np.float32)
    started = time.time()
    with torch.inference_mode():
        for position, path in enumerate(paths):
            features[position] = encode(model, preprocess(str(PROJECT_ROOT / path)).waveform, device)
            if (position + 1) % 200 == 0 or position + 1 == len(paths):
                elapsed = time.time() - started
                done = position + 1
                print(
                    f"  {done}/{len(paths)} | {done / elapsed:.2f} samples/s | "
                    f"{elapsed / 60:.1f} min",
                    flush=True,
                )

    out_path = OUT_PATH if not args.limit else OUT_PATH.with_name("hubert_base_features_smoke.npz")
    np.savez_compressed(out_path, X=features, sample_id=ids)
    print(f"saved {features.shape} -> {out_path}", flush=True)
    if args.limit:
        print(
            "smoke output is not the default input of redivide_hubert.py; "
            f"pass --features {out_path.relative_to(PROJECT_ROOT)} to use it",
            flush=True,
        )


if __name__ == "__main__":
    main()
