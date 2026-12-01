# Architecture and contracts

Input -> audio preprocessing -> parallel acoustic and semantic branches -> fusion -> dialogue/LLM -> TTS/UI.

- Audio: mono 16 kHz waveform, preserve useful amplitude and pause cues. 25 ms frame, 10 ms hop, FFT 512, 40 Mel bands, 13 MFCC coefficients. Traditional features: 26 MFCC, 26 delta, 26 delta-delta, 4 F0, 3 RMS, 2 ZCR, 2 pause = 89 features.
- Acoustic: compare traditional classifiers and emotion2vec+. Semantic: ASR followed by TF-IDF/logistic regression; BERT optional. Do not feed ASR emotion tags into the text branch.
- Labels are ordered `happy, sad, angry, neutral`. Valid probability arrays have four finite nonnegative values summing to one. An unavailable branch uses `available=False` and `probabilities=None`. Do not force out-of-scope predictions into the four classes. `uncertain` is a rejection state, not a fifth training class.
- Fixed fusion: alpha * Pa + (1-alpha) * Pt. Tune a fixed baseline on validation data in addition to 0.5. Adaptive: C(P)=1-H(P)/log(4), alpha=(Ca+eps)/(Ca+Ct+2eps). Optional quality/reliability weighting and Jensen-Shannon conflict detection; calibrate/tune on validation only. If one branch fails, use the other; if both fail, return an explicit error.
- Use `core/schemas.py` and the declared module function signatures. Initialize model instances once. Avoid leaking test data into training, preprocessing, or threshold tuning.
- Dialogue uses predicted emotion as tentative context, not as evidence of a person's actual mental state. Online services must fail gracefully to text or rules.
- Dataset metadata: sample_id, audio_path, transcript, emotion, speaker_id, split. Use official or speaker/dialogue-disjoint splits. Verify data licenses and consent.
- Evaluation: acoustic model comparison, text model comparison using human vs ASR transcripts, single-modal/fixed/adaptive fusion, optional noise and interaction evaluation. Report Accuracy, Macro-F1, confusion matrix, CER and latency; for rejection include coverage and selective accuracy. Report actual results, not simulated values.
