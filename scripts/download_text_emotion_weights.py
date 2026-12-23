"""Download the pretrained encoder and tokenizer used by semantic.train."""

import argparse
import hashlib
from pathlib import Path
from typing import NamedTuple

from huggingface_hub import hf_hub_download


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"


class ModelSource(NamedTuple):
    repo: str
    revision: str
    weights: str
    sha256: str
    files: tuple[str, ...]


BASE_TOKENIZER_FILES = (
    "config.json",
    "vocab.txt",
    "tokenizer_config.json",
    "tokenizer.json",
)
HFL_TOKENIZER_FILES = (*BASE_TOKENIZER_FILES, "special_tokens_map.json")


SOURCES = {
    "bert": ModelSource(
        "google-bert/bert-base-chinese",
        "8f23c25b06e129b6c986331a13d8d025a92cf0ea",
        "model.safetensors",
        "3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3",
        BASE_TOKENIZER_FILES,
    ),
    "macbert": ModelSource(
        "hfl/chinese-macbert-base",
        "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1",
        "pytorch_model.bin",
        "db0506d985574b80c33eec1cf13bd4c130585568753175871095ca13dbad9e23",
        HFL_TOKENIZER_FILES,
    ),
    "macbert-large": ModelSource(
        "hfl/chinese-macbert-large",
        "1cf2677c782975600ce58e2961656b1b29eddbae",
        "pytorch_model.bin",
        "4737fa54397e1090c49e2de6e6329e21f044c9e2476275adb9522de6b1c22e9a",
        HFL_TOKENIZER_FILES,
    ),
}


def model_directory(model: str, root: Path = MODELS_DIR) -> Path:
    return root / SOURCES[model].repo.split("/")[-1]


def fetch_file(source: ModelSource, filename: str, destination: Path) -> None:
    for force in (False, True):
        try:
            path = Path(
                hf_hub_download(
                    repo_id=source.repo,
                    filename=filename,
                    revision=source.revision,
                    local_dir=destination,
                    force_download=force,
                )
            )
            if filename == source.weights:
                with path.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
                if digest != source.sha256:
                    raise OSError(f"SHA-256 mismatch for {path}")
            return
        except OSError:
            if force:
                raise
            print(f"Retrying {filename} with a fresh download...", flush=True)


def download(model: str, root: Path) -> Path:
    source = SOURCES[model]
    destination = model_directory(model, root)
    for filename in (*source.files, source.weights):
        fetch_file(source, filename, destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SOURCES, default="macbert-large")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    path = download(args.model, args.models_dir.expanduser().resolve())
    print(f"Verified pretrained weights and tokenizer: {path}")


if __name__ == "__main__":
    main()
