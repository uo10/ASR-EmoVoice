"""Download the offline Kokoro v1.1 INT8 bundle for sherpa-onnx (Python 3.10+)."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

NAME = "kokoro-int8-multi-lang-v1_1"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models" / NAME
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{NAME}.tar.bz2"
SHA256 = "259c9c8bc906d6078e4e0570421885dabb68b539c2f970fcbb890a58eeaf3e9c"
REQUIRED = (
    "model.int8.onnx", "voices.bin", "tokens.txt", "lexicon-zh.txt",
    "date-zh.fst", "number-zh.fst", "phone-zh.fst", "espeak-ng-data/phondata",
)


def fetch(archive: Path) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as out:
        total = response.headers.get("Content-Length", "?")
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
            digest.update(chunk)
            print(f"\rDownloading {out.tell()} / {total} bytes", end="", flush=True)
        print()
    if digest.hexdigest() != SHA256:
        raise ValueError("Archive SHA-256 mismatch. Check the connection and retry.")


def install(target: Path) -> None:
    if target.exists():
        if all((target / name).is_file() and (target / name).stat().st_size
               for name in REQUIRED):
            print(f"Already installed: {target}")
            return
        if not target.is_dir() or any(target.iterdir()):
            raise ValueError(f"Incomplete or occupied destination: {target}. Use --output-dir.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / "kokoro.tar.bz2"
        fetch(archive)
        print("SHA-256 verified. Extracting...", flush=True)
        staged = Path(temp) / NAME
        with tarfile.open(archive, "r:bz2") as bundle:
            for member in bundle:
                if member.isdir():
                    continue
                path = (Path(temp) / member.name).resolve()
                if not member.isfile() or not path.is_relative_to(staged):
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        for name in REQUIRED:
            if not (staged / name).is_file() or not (staged / name).stat().st_size:
                raise ValueError(f"Missing or empty bundle file: {name}")
        if target.exists():
            target.rmdir()  # Only an empty destination can be replaced.
        staged.rename(target)
    print(f"Installed: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR,
                        help=f"Exact model directory (default: {DEFAULT_DIR})")
    args = parser.parse_args()
    try:
        install(args.output_dir.expanduser().resolve())
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")
