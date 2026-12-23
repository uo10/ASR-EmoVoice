# Desktop client and voice model results

The Windows desktop client passed all five unit tests and both Playwright tests. In a separate voice test, the Python worker transcribed a speech sample, classified its emotion and generated 8.36 seconds of audio.

## Desktop client

| Check | Result | Coverage |
| --- | --- | --- |
| TypeScript and Electron build | Passed | Type checking and production builds for the main process, preload script and renderer |
| Vitest | 5 of 5 passed | Interaction state, cancellation, message validation, session isolation and worker recovery |
| Playwright with a mock voice service | Passed | Recording controls, transcript review, playback controls, saved conversations and compact layout |
| Playwright with the Python worker | Passed | The client displayed the ready state after loading voice activity detection and speech recognition models |

The [desktop test results](desktop-tests.json) show no skipped tests or retries.

## Voice model output

| Model | Result for one spoken input |
| --- | --- |
| FSMN-VAD and Qwen3-ASR-0.6B | A 27-character transcript |
| MacBERT-base | The highest of seven emotion probabilities was 52.06% for neutral. The probabilities summed to one within the configured tolerance. |
| Kokoro v1.1 INT8 | 200,695 audio samples at 24 kHz, with a peak amplitude of 0.4541 |

The [voice measurements](voice-inference.json) include all seven probabilities and the audio signal statistics. The input was a prerecorded Kokoro sample. For recognition accuracy on human speech, see the [EmotionTalk transcript comparison](transcript-comparison.md).

The emotion prediction came from text alone because the emotion2vec acoustic model weights were unavailable. The test used an in-memory audio output and a local reply. It did not evaluate acoustic and text fusion, physical audio devices or an online language model.
