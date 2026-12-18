"""手动测试麦克风录音、断句转写和可选的语义情绪预测。"""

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
        "--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Qwen3-ASR 模型目录"
    )
    parser.add_argument(
        "--vad-dir", type=Path, default=DEFAULT_VAD_DIR, help="FSMN-VAD 模型目录"
    )
    parser.add_argument(
        "--emotion-model-dir", type=Path, help="指定单句 MacBERT 检查点以显示语义情绪"
    )
    parser.add_argument("--device", help="推理设备，例如 cuda:0 或 cpu，默认自动选择")
    parser.add_argument("--input-device", type=int, help="麦克风设备编号，默认使用系统输入设备")
    parser.add_argument("--list-devices", action="store_true", help="列出录音设备并退出")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        for index, info in enumerate(sd.query_devices()):
            if info["max_input_channels"] > 0:
                print(f"{index}: {info['name']} ({sd.query_hostapis(info['hostapi'])['name']})")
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
                        f"语义情绪 {emotion.label}  置信度 {emotion.confidence:.1%}  "
                        f"{emotion.latency_ms:.1f} ms",
                        file=sys.stderr,
                        flush=True,
                    )

    def ready(device_name: str) -> None:
        print(f"正在监听 {device_name}。请说话，按 Ctrl+C 结束。", file=sys.stderr, flush=True)

    def request_stop(_signum, _frame) -> None:
        stop.set()

    try:
        print("正在加载本地 VAD 和 ASR 模型…", file=sys.stderr, flush=True)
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
        print(f"转写已停止：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
