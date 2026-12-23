"""Paired EmotionTalk evaluation. Run python -m experiments.evaluate_asr --help."""

import argparse
import csv
import json
import unicodedata
from pathlib import Path

from core.schemas import AudioSample
from experiments.evaluate_text import (
    METADATA_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    accepted_metrics,
    load_split,
    save_predictions,
)
from semantic.asr import clean_transcript
from semantic.macbert import DEFAULT_MODEL_DIR, MacBERTEmotion
from semantic.qwen_asr import DEFAULT_MODEL_DIR as ASR_DIR
from semantic.qwen_asr import QwenASR
from semantic.text_emotion import predict_text_batch


def normalize_text(text: str) -> str:
    """Keep Unicode letters and numbers after compatibility and case folding."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def edit_distance(ref: str, hyp: str) -> int:
    """Unit-cost Levenshtein distance."""
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        curr = [i]
        for j, b in enumerate(hyp, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (a != b)))
        prev = curr
    return prev[-1]


def corpus_cer(references: list[str], hypotheses: list[str]) -> dict:
    chars = edits = empty_refs = empty_hyps = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        ref, hyp = normalize_text(ref), normalize_text(hyp)
        chars += len(ref)
        edits += edit_distance(ref, hyp)
        empty_refs += not ref
        empty_hyps += not hyp
    return {
        "reference_chars": chars,
        "edits": edits,
        "cer": edits / chars if chars else None,
        "empty_references": empty_refs,
        "empty_hypotheses": empty_hyps,
    }


def read_audio(path: Path) -> AudioSample:
    import soundfile as sf
    import soxr

    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(waveform):
        raise ValueError(f"Empty audio: {path}")
    mono = waveform.mean(axis=1)
    if rate != 16000:
        mono = soxr.resample(mono, rate, 16000)
    return AudioSample(mono, 16000)


def transcribe(rows, model, batch_size, destination):
    texts = []
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "transcript"])
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            samples = [read_audio(PROJECT_ROOT / row["audio_path"]) for row in batch]
            for row, text in zip(batch, model.recognize_batch(samples), strict=True):
                text = clean_transcript(text)
                writer.writerow([row["sample_id"], text])
                texts.append(text)
            stream.flush()
            print(f"ASR {len(texts)}/{len(rows)}", flush=True)
    return texts


def score(rows, texts, backend, batch_size, path):
    results = []
    for start in range(0, len(texts), batch_size):
        results.extend(
            predict_text_batch(texts[start : start + batch_size], backend=backend)
        )
    save_predictions(rows, results, path)
    truth = [row["emotion"] for row in rows]
    labels = [r.label for r in results]
    # 'uncertain' is outside the seven classes, so abstentions count as misses.
    full = accepted_metrics(truth, labels)
    keep = [i for i, r in enumerate(results) if r.available]
    return {
        "available": len(keep),
        "coverage": len(keep) / len(rows),
        "full_accuracy": full["accuracy"],
        "full_macro_f1": full["macro_f1"],
        "accepted_metrics": accepted_metrics(
            [truth[i] for i in keep], [labels[i] for i in keep]
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, default=METADATA_PATH)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--asr-model", type=Path, default=ASR_DIR)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "asr")
    args = p.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        p.error("batch-size must be positive and limit nonnegative")
    rows = load_split(args.metadata, args.split, args.limit)
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    refs = [row["transcript"] for row in rows]
    asr = QwenASR(args.asr_model, device=args.device, batch_size=args.batch_size)
    hyps = transcribe(rows, asr, args.batch_size, out / "transcripts.csv")
    del asr
    backend = MacBERTEmotion(args.checkpoint, device=args.device)
    summary = {
        "split": args.split,
        "total": len(rows),
        "batch_size": args.batch_size,
        "asr_model": args.asr_model.name,
        "checkpoint": "/".join(args.checkpoint.parts[-2:]),
    }
    for name, texts in [("human", refs), ("asr", hyps)]:
        summary[name] = {
            **corpus_cer(refs, texts),
            **score(
                rows, texts, backend, args.batch_size, out / f"{name}_predictions.csv"
            ),
        }
    data = json.dumps(summary, ensure_ascii=False, indent=2)
    (out / "metrics.json").write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
