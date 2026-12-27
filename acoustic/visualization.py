"""JSON-ready chart data for the acoustic branch. Owner: B.

The Electron client renders charts itself, so this module returns plain
JSON-serialisable dictionaries instead of matplotlib figures. Every series is
down-sampled to a bounded number of points and rounded, and the payload is
guaranteed to contain only finite numbers (``json.dumps(..., allow_nan=False)``
is safe).

Contract version: ``acoustic-viz-v1``. See
``docs/report/acoustic-visualization-contract.md``.

Usage:
    python -m acoustic.visualization --audio path/to/clip.wav --out payload.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from audio.feature_extraction import (
    FRAME_LENGTH,
    HOP_LENGTH,
    N_MFCC,
    PAUSE_FLOOR,
    PAUSE_RATIO,
    frame_series,
)
from core.schemas import DATASET_LABELS, NUM_CLASSES, AudioSample, EmotionResult

CONTRACT_VERSION = "acoustic-viz-v1"
DEFAULT_MAX_POINTS = 1500
DEFAULT_MAX_FRAMES = 300


def _finite(values: np.ndarray, digits: int = 4) -> list[float]:
    """Round to JSON-friendly floats, replacing NaN/inf with 0."""
    array = np.nan_to_num(
        np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    return [round(float(value), digits) for value in array]


def _block_peak(
    values: np.ndarray, times_ms: np.ndarray, max_points: int
) -> tuple[list[float], list[float]]:
    """Reduce a waveform to block-wise peak values while keeping the time span."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if max_points < 2:
        raise ValueError("max_points must be at least 2")
    if values.size <= max_points:
        return _finite(times_ms, 2), _finite(values, 5)

    step = math.ceil(values.size / max_points)
    usable = (values.size // step) * step
    blocks = values[:usable].reshape(-1, step)
    picked = blocks[np.arange(blocks.shape[0]), np.argmax(np.abs(blocks), axis=1)]
    block_times = times_ms[:usable].reshape(-1, step).mean(axis=1)
    return _finite(block_times, 2), _finite(picked, 5)


def _sample_indices(size: int, limit: int) -> np.ndarray:
    if size <= limit:
        return np.arange(size)
    return np.unique(np.linspace(0, size - 1, limit).astype(int))


def waveform_chart(
    audio: AudioSample, max_points: int = DEFAULT_MAX_POINTS
) -> dict[str, object]:
    """Down-sampled waveform envelope."""
    waveform = np.asarray(audio.waveform, dtype=np.float32).reshape(-1)
    if waveform.size == 0:
        raise ValueError("cannot build a waveform chart from an empty waveform")

    sample_rate = int(audio.sample_rate)
    times_ms = np.arange(waveform.size) / sample_rate * 1000.0
    t_ms, amplitude = _block_peak(waveform, times_ms, max_points)
    return {
        "kind": "waveform",
        "sample_rate": sample_rate,
        "duration_ms": round(waveform.size / sample_rate * 1000.0, 2),
        "t_ms": t_ms,
        "amplitude": amplitude,
    }


def mfcc_chart(
    audio: AudioSample,
    max_frames: int = DEFAULT_MAX_FRAMES,
    series: dict | None = None,
) -> dict[str, object]:
    """Frame-level MFCC heat map (frames x n_mfcc)."""
    series = series or frame_series(audio)
    mfcc = np.asarray(series["mfcc"], dtype=np.float64)
    sample_rate = int(series["sample_rate"])
    indices = _sample_indices(mfcc.shape[1], max_frames)
    times_ms = (indices * HOP_LENGTH + FRAME_LENGTH / 2) / sample_rate * 1000.0
    return {
        "kind": "mfcc",
        "n_mfcc": int(mfcc.shape[0]),
        "t_ms": _finite(times_ms, 2),
        "values": [_finite(mfcc[:, index], 4) for index in indices],
    }


def rms_chart(
    audio: AudioSample,
    max_points: int = DEFAULT_MAX_FRAMES,
    series: dict | None = None,
) -> dict[str, object]:
    """Frame-level RMS energy."""
    series = series or frame_series(audio)
    rms = np.asarray(series["rms"], dtype=np.float64)
    sample_rate = int(series["sample_rate"])
    indices = _sample_indices(rms.size, max_points)
    times_ms = (indices * HOP_LENGTH + FRAME_LENGTH / 2) / sample_rate * 1000.0
    return {
        "kind": "rms",
        "t_ms": _finite(times_ms, 2),
        "rms": _finite(rms[indices], 6),
    }


def f0_chart(
    audio: AudioSample,
    max_points: int = DEFAULT_MAX_FRAMES,
    series: dict | None = None,
) -> dict[str, object]:
    """Frame-level F0 with a voiced flag derived from the RMS pause threshold."""
    series = series or frame_series(audio)
    f0 = np.asarray(series["f0"], dtype=np.float64)
    rms = np.asarray(series["rms"], dtype=np.float64)
    sample_rate = int(series["sample_rate"])

    threshold = (
        max(PAUSE_FLOOR, PAUSE_RATIO * float(np.percentile(rms, 90)))
        if rms.size
        else PAUSE_FLOOR
    )
    voiced = rms >= threshold
    indices = _sample_indices(f0.size, max_points)
    times_ms = (indices * HOP_LENGTH + FRAME_LENGTH / 2) / sample_rate * 1000.0
    return {
        "kind": "f0",
        "t_ms": _finite(times_ms, 2),
        "f0_hz": _finite(f0[indices], 2),
        "voiced": [bool(flag) for flag in voiced[indices]],
    }


def distribution_chart(result: EmotionResult) -> dict[str, object]:
    """Prediction distribution for the seven labels, or a rejection marker."""
    if not result.available or result.probabilities is None:
        return {
            "kind": "distribution",
            "labels": list(DATASET_LABELS),
            "probabilities": None,
            "label": result.label,
            "available": False,
        }

    probabilities = np.asarray(result.probabilities, dtype=np.float64).reshape(-1)
    if probabilities.size != NUM_CLASSES:
        raise ValueError(
            f"expected {NUM_CLASSES} probabilities, got {probabilities.size}"
        )
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    total = float(probabilities.sum())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"probabilities must sum to 1, got {total}")

    return {
        "kind": "distribution",
        "labels": list(DATASET_LABELS),
        "probabilities": _finite(probabilities, 6),
        "label": result.label,
        "confidence": round(float(result.confidence), 6),
        "quality": round(float(result.quality), 6),
        "latency_ms": round(float(result.latency_ms), 3),
        "available": True,
    }


def chart_payload(
    audio: AudioSample,
    result: EmotionResult | None = None,
    *,
    max_points: int = DEFAULT_MAX_POINTS,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> dict[str, object]:
    """Return every chart in one payload, computing frame features once."""
    waveform = np.asarray(audio.waveform, dtype=np.float32).reshape(-1)
    if waveform.size == 0:
        raise ValueError("cannot build chart payload from an empty waveform")

    series = frame_series(audio)
    payload: dict[str, object] = {
        "contract_version": CONTRACT_VERSION,
        "meta": {
            "sample_rate": int(audio.sample_rate),
            "duration_ms": round(waveform.size / int(audio.sample_rate) * 1000.0, 2),
            "frame_length": FRAME_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mfcc": N_MFCC,
            "labels": list(DATASET_LABELS),
        },
        "waveform": waveform_chart(audio, max_points),
        "mfcc": mfcc_chart(audio, max_frames, series=series),
        "rms": rms_chart(audio, max_frames, series=series),
        "f0": f0_chart(audio, max_frames, series=series),
    }
    if result is not None:
        payload["distribution"] = distribution_chart(result)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump acoustic chart data as JSON")
    parser.add_argument("--audio", required=True, help="path to a wav file")
    parser.add_argument("--out", type=Path, help="output JSON path (default: stdout)")
    parser.add_argument("--max-points", type=int, default=DEFAULT_MAX_POINTS)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    args = parser.parse_args()

    from audio.preprocessing import preprocess

    audio = preprocess(args.audio)
    payload = chart_payload(
        audio, max_points=args.max_points, max_frames=args.max_frames
    )
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text.encode('utf-8')) / 1024:.1f} KiB)")
    else:
        print(text)


if __name__ == "__main__":
    main()
