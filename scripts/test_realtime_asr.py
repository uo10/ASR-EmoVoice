"""Manually test microphone capture, utterance segmentation, transcription, and optional text-based emotion prediction."""

import argparse
import signal
import sys
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event


def main() -> int:
    from audio.vad import DEFAULT_VAD_DIR, FsmnSpeechSegmenter
    from core.schemas import ASRResult, AudioSample
    from interaction.live_asr import transcribe_microphone
    from semantic.macbert import MacBERTEmotion
    from semantic.qwen_asr import DEFAULT_MODEL_DIR, QwenASR
    from semantic.text_emotion import predict_text

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Qwen3-ASR model directory",
    )
    parser.add_argument(
        "--vad-dir", type=Path, default=DEFAULT_VAD_DIR, help="FSMN-VAD model directory"
    )
    parser.add_argument(
        "--emotion-model-dir",
        type=Path,
        help="Path to a single-utterance MacBERT checkpoint to enable emotion prediction",
    )
    parser.add_argument(
        "--device", help="Inference device, e.g. cuda:0 or cpu (default: auto-select)"
    )
    parser.add_argument(
        "--input-device",
        type=int,
        help="Microphone device ID (default: system input device)",
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List input devices and exit"
    )
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        for index, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] > 0:
                print(
                    f"{index}: {info['name']} ({sd.query_hostapis(info['hostapi'])['name']})"
                )
        return 0

    stop = Event()
    emotion_backend = None

    def print_transcript(_audio: AudioSample, result: ASRResult) -> None:
        if result.available:
            print(result.text, flush=True)
            if emotion_backend is not None:
                emotion = predict_text(result.text, backend=emotion_backend)
                if emotion.available:
                    print(
                        f"Text emotion: {emotion.label}  Confidence: {emotion.confidence:.1%}  "
                        f"{emotion.latency_ms:.1f} ms",
                        file=sys.stderr,
                        flush=True,
                    )

    def ready(device_name: str) -> None:
        print(
            f"Listening on {device_name}. Speak now. Press Ctrl+C to stop.",
            file=sys.stderr,
            flush=True,
        )

    def request_stop(_signum, _frame) -> None:
        stop.set()

    try:
        print("Loading local VAD and ASR models...", file=sys.stderr, flush=True)
        with redirect_stdout(sys.stderr):
            segmenter = FsmnSpeechSegmenter.from_directory(args.vad_dir)
            backend = QwenASR(args.model_dir, device=args.device)
            if args.emotion_model_dir is not None:
                emotion_backend = MacBERTEmotion(
                    args.emotion_model_dir, device=args.device
                )
        previous = signal.signal(signal.SIGINT, request_stop)
        try:
            transcribe_microphone(
                backend,
                segmenter,
                print_transcript,
                stop=stop,
                input_device=args.input_device,
                on_ready=ready,
            )
        finally:
            signal.signal(signal.SIGINT, previous)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Transcription stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
