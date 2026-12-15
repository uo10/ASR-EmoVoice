"""Collect the ten re-division runs into one table. Owner: B.

Reads the per-family summary files produced by
``redivide_traditional.py``, ``redivide_zeroshot.py`` and
``redivide_finetune.py``, and writes ``experiments/results/redivide/summary.json``.

Usage
    python scripts/redivide_summarize.py
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "experiments/results/redivide"

DISPLAY = {
    "mfcc_svm": "78d + SVM (MFCC)",
    "full_svm": "89d + SVM (full)",
    "full_rf": "89d + RF (full)",
    "hubert_svm": "HuBERT Base + SVM (768d)",
    "hubert_base_finetune": "HuBERT Base finetune (768d)",
    "emotion2vec_plus_large_zero_shot": "emotion2vec+ zero-shot",
    "emotion2vec_plus_large_finetune": "emotion2vec+ finetune",
}
FAMILY = {
    "mfcc_svm": "traditional",
    "full_svm": "traditional",
    "full_rf": "traditional",
    "hubert_svm": "frozen-hubert",
    "hubert_base_finetune": "finetune-hubert",
    "emotion2vec_plus_large_zero_shot": "zero-shot",
    "emotion2vec_plus_large_finetune": "finetune",
}
ORDER = ["mfcc_svm", "full_svm", "full_rf", "hubert_svm", "hubert_base_finetune",
         "emotion2vec_plus_large_zero_shot", "emotion2vec_plus_large_finetune"]
DIRS = {"frozen-hubert": "hubert", "zero-shot": "zeroshot", "finetune-hubert": "hubert_finetune"}
PROTOCOLS = ["random_9to1", "strict_9to1"]


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def detail_path(family: str, protocol: str, model: str) -> Path | None:
    """Locate the per-run detail file, or ``None`` when it is not unambiguous."""
    directory = OUT_DIR / DIRS.get(family, family) / protocol
    if not directory.is_dir():
        return None

    named = sorted(directory.glob(f"*{model}*metrics.json"))
    if len(named) == 1:
        return named[0]

    # Fine-tuning families write a single unnamed ``metrics.json``; never fall
    # back to another run's ``<model>_metrics.json`` when the model name misses.
    fallback = directory / "metrics.json"
    return fallback if fallback.exists() else None


def load_ua(family: str, protocol: str, model: str) -> float | None:
    """Unweighted average recall (mean per-class recall) from the detail file."""
    path = detail_path(family, protocol, model)
    if path is None:
        return None
    detail = json.loads(path.read_text(encoding="utf-8"))
    block = detail.get("metrics") or detail.get("accepted_metrics") or detail.get("test") or {}
    recalls = block.get("per_class_recall")
    if not recalls:
        return None
    return sum(recalls.values()) / len(recalls)


def main() -> None:
    rows = []
    for name in ["traditional", "hubert", "hubert_finetune", "zeroshot", "finetune"]:
        rows.extend(load(OUT_DIR / name / "summary.json"))

    split_summary = json.loads((OUT_DIR / "splits/split_summary.json").read_text(encoding="utf-8"))
    results = []
    for model in ORDER:
        for protocol in PROTOCOLS:
            match = [r for r in rows if r.get("model") == model and r.get("protocol") == protocol]
            if not match:
                continue
            item = match[0]
            results.append({
                "protocol": protocol,
                "family": FAMILY[model],
                "config": DISPLAY[model],
                "accuracy": item["accuracy"],
                "macro_f1": item["macro_f1"],
                "weighted_f1": item.get("weighted_f1"),
                "ua": load_ua(FAMILY[model], protocol, model),
                "coverage": item.get("coverage", 1.0),
                "train_size": item.get("train_size", split_summary[protocol.split("_")[0]]["train"]),
                "test_size": item.get("test_size", split_summary[protocol.split("_")[0]]["test"]),
            })

    report = {
        "protocols": {
            "random_9to1": {
                "description": "Per-class random 9:1 split, speakers may overlap (relaxed upper bound)",
                "train": split_summary["random"]["train"],
                "test": split_summary["random"]["test"],
                "shared_speakers": len(split_summary["random"]["shared_speakers"]),
            },
            "strict_9to1": {
                "description": "Old G split, validation folded away, zero shared speakers",
                "train": split_summary["strict"]["train"],
                "test": split_summary["strict"]["test"],
                "shared_speakers": 0,
            },
        },
        "count": len(results),
        "results": results,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    header = "| protocol | config | Acc (WA) | UA | Macro-F1 | Weighted-F1 | coverage |"
    print(header)
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in results:
        weighted = "-" if row["weighted_f1"] is None else f"{row['weighted_f1']:.4f}"
        ua = "-" if row["ua"] is None else f"{row['ua']:.4f}"
        print(
            f"| {row['protocol']} | {row['config']} | {row['accuracy']:.4f} | "
            f"{ua} | {row['macro_f1']:.4f} | {weighted} | {row['coverage']:.3f} |"
        )


if __name__ == "__main__":
    main()
