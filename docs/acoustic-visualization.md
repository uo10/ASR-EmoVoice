# Acoustic charts in Electron

For audio turns, [speech.respond](../interaction/speech.py) passes a callback to
`process_turn`. The callback emits an `analysis` event containing `labels`,
`acoustic`, `semantic` and `fusion`. Text-only turns skip this callback.
The acoustic backend supplies an `EmotionResult` through the pipeline.
The renderer draws the chart, so no Python plotting function is required.

## Example acoustic result

This fragment shows two fields of the event payload. Keep the semantic and
fusion fields when sending a complete event.

```json
{
  "labels": ["happy", "sad", "angry", "neutral", "surprised", "disgusted", "fearful"],
  "acoustic": {
    "available": true,
    "probabilities": [0.1, 0.05, 0.05, 0.6, 0.1, 0.05, 0.05],
    "label": "neutral",
    "quality": 0.8,
    "confidence": 0.48,
    "latency_ms": 32.5
  }
}
```

Use the following rules from [analysisSchema](../client/src/shared/contracts.ts).

- Pair each probability with the label at the same index in `DATASET_LABELS`.
  The seven nonnegative values must sum to one within 1e-6.
- Use the first maximum for the label. Acoustic confidence equals the maximum
  probability times quality, the retained mass of the seven known classes.
  Both quality and confidence range from zero to one.
- For an unavailable branch, send `available=false`, `probabilities=null`,
  `label="uncertain"` and zero confidence. Preserve elapsed milliseconds.
  Skip the missing series. A rejected fusion may still have a distribution.

## Adding a chart

The [renderer store](../client/src/renderer/src/store.ts) receives the event
over Electron IPC. In [EmotionPanel](../client/src/renderer/src/EmotionPanel.tsx),
use `analysis.labels` and `analysis.acoustic.probabilities` for the series.
Read weights and conflict from `analysis.fusion`. Keep label order consistent
across all series. For new measurements, extend the Python serializer and
TypeScript schema together and handle older messages missing the field.
