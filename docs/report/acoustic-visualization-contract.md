# Acoustic Visualisation Contract (`acoustic-viz-v1`)

Owner: B. Consumer: the Electron client (C). Status: contract drafted and
verified against a real clip locally; client wiring still needs C's confirmation.

The client renders charts itself, so the backend does not produce images. It
returns plain JSON that is safe to send over IPC/HTTP: every number is finite,
every series is down-sampled, and no NumPy types leak into the payload.

## Producer

```python
from audio.preprocessing import preprocess
from acoustic.traditional_ser import predict_acoustic
from acoustic.visualization import chart_payload

audio = preprocess("clip.wav")
result = predict_acoustic(audio)          # or hubert_ser / pretrained_ser
payload = chart_payload(audio, result)     # dict, JSON-serialisable
```

Individual charts are also available: `waveform_chart`, `mfcc_chart`,
`rms_chart`, `f0_chart`, `distribution_chart`.

Command line dump (no prediction, charts only):

```bash
python -m acoustic.visualization --audio clip.wav --out payload.json
```

## Payload

```json
{
  "contract_version": "acoustic-viz-v1",
  "meta": {
    "sample_rate": 16000,
    "duration_ms": 3583.62,
    "frame_length": 400,
    "hop_length": 160,
    "n_mfcc": 13,
    "labels": ["happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful"]
  },
  "waveform": {
    "kind": "waveform",
    "sample_rate": 16000,
    "duration_ms": 3583.62,
    "t_ms": [0.0, 2.44, 4.88],
    "amplitude": [0.0123, -0.0456, 0.0789]
  },
  "mfcc": {
    "kind": "mfcc",
    "n_mfcc": 13,
    "t_ms": [12.5, 24.4, 36.3],
    "values": [[-120.1, 45.2, "..."], ["..."]]
  },
  "rms": {
    "kind": "rms",
    "t_ms": [12.5, 24.4],
    "rms": [0.0312, 0.0287]
  },
  "f0": {
    "kind": "f0",
    "t_ms": [12.5, 24.4],
    "f0_hz": [212.4, 218.9],
    "voiced": [true, false]
  },
  "distribution": {
    "kind": "distribution",
    "labels": ["happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful"],
    "probabilities": [0.05, 0.02, 0.08, 0.78, 0.03, 0.02, 0.02],
    "label": "neutral",
    "confidence": 0.78,
    "quality": 1.0,
    "latency_ms": 41.2,
    "available": true
  }
}
```

`distribution` is omitted when `chart_payload` is called without a result.
`probabilities` is `null` and `available` is `false` for a rejected sample;
the client should show the `uncertain` state instead of a bar chart.

## Field rules

| Field | Rule |
| --- | --- |
| `t_ms` | milliseconds, non-decreasing, frame centre for frame series |
| `waveform.amplitude` | normalised samples, block-wise peak, `max_points` (default 1500) |
| `waveform.duration_ms` | full clip duration, independent of down-sampling |
| `mfcc.values` | `frames x 13` coefficients, `max_frames` (default 300), rounding 4 dp |
| `mfcc.t_ms` | one timestamp per row of `values` |
| `rms.rms` | frame RMS, rounding 6 dp |
| `f0.f0_hz` | frame F0 in Hz; ignore entries where `voiced` is `false` |
| `f0.voiced` | false when frame RMS is below the pause threshold used at training time |
| `distribution.probabilities` | seven values in `meta.labels` order, sum to 1 |
| `distribution.confidence` | `max(probabilities) * quality`, same rule as `EmotionResult` |
| numbers | finite only; `json.dumps(..., allow_nan=False)` must succeed |

Limits: a 3.6 s clip produces about 77 KiB of JSON (1470 waveform points,
300 MFCC frames). Suggested client cap: request `max_points=800`,
`max_frames=200` for live redraws, full resolution only for the final view.

## Rendering hints

- waveform: line or area, x from `t_ms`, y in `[-1, 1]`
- MFCC: heat map, x = `t_ms`, y = 13 coefficients, diverging palette
- F0: line split into voiced segments, gaps where `voiced` is false
- RMS: filled area, useful for pause/silence shading
- distribution: bars in `meta.labels` order, highlight `label`

## Integration record

| Date | Item | Evidence |
| --- | --- | --- |
| 2026-12-24 | Local end-to-end smoke | `data/processed/wav/G00001/G00001_02/G00001_02_01/G00001_02_01_002.wav`, 3583.62 ms, 1470 waveform points, 300 MFCC frames, payload 76,981 bytes, prediction `neutral` via `acoustic.traditional_ser` |
| 2026-12-24 | Unit tests | `tests/test_visualization.py` 7 tests: bounds, finiteness, alignment, rejection, strict JSON |
| pending | Client wiring | C to confirm transport (IPC vs HTTP) and which charts the client renders |

Environment note: if feature extraction feels slow in a fresh process, set
`NUMBA_CACHE_DIR` to a writable directory inside the workspace. In this
sandbox the default cache location (site-packages) is not writable, so librosa
recompiles pitch helpers on every start.
