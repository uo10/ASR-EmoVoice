"""Run native speech inference in a separate process using newline-delimited JSON."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Turn:
    """One microphone, one pending in-memory recording, one consumer."""

    def __init__(self, scope=None):
        self.scope = scope
        self.stop = threading.Event()
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.audio = None

    def retain(self, audio):
        with self.lock:
            if not self.cancelled.is_set():
                self.audio = audio

    def take(self):
        with self.lock:
            audio, self.audio = self.audio, None
            return audio

    def cancel(self):
        self.cancelled.set()
        self.stop.set()
        self.take()


def parse(line):
    command = json.loads(line)
    if not isinstance(command, list) or len(command) != 2:
        raise ValueError
    action, payload = command
    if action not in ("record", "upload", "reply", "stop", "cancel") or not isinstance(payload, dict):
        raise ValueError
    if action == "upload":
        if not isinstance(payload.get("path"), str) or not payload["path"].strip():
            raise ValueError
    keys = ("session_id", "request_id")
    scope = None
    if any(key in payload for key in keys):
        if not all(isinstance(payload.get(k), str) and payload[k].strip() for k in keys):
            raise ValueError
        scope = {key: payload[key] for key in keys}
    return action, payload, scope


def main():
    output = sys.stdout
    # Model libraries can print progress on stdout. Keep the protocol separate.
    sys.stdout = sys.stderr
    from interaction.speech import recognizer, record, respond, speak, transcribe_file

    output_lock = threading.Lock()

    def write(kind, data=None, scope=None):
        # Capture, warmup and decoding can emit concurrently.
        with output_lock:
            message = [kind, data, scope] if scope else [kind, data]
            print(json.dumps(message, allow_nan=False), file=output, flush=True)

    def run(action, payload, turn, audio):
        def emit(kind, data=None):
            if not turn.cancelled.is_set():
                write(kind, data, turn.scope)

        stop = turn.stop
        if turn.cancelled.is_set():
            return
        try:
            if action == "record":
                if turn.scope:
                    record(stop, emit, retain=turn.retain, cancelled=turn.cancelled)
                else:
                    record(stop, emit)
                return
            if action == "upload":
                transcribe_file(
                    payload["path"],
                    emit,
                    retain=turn.retain if turn.scope else None,
                    cancelled=turn.cancelled,
                )
                return
            kwargs = {"audio": audio, "cancelled": turn.cancelled} if turn.scope else {}
            response = respond(payload["text"], payload["history"], emit, **kwargs)
            del audio, kwargs
            if response is None:
                return
            reply, emotion = response
        except Exception as exc:
            print(type(exc).__name__, file=sys.stderr)
            if action in ("record", "upload"):
                if isinstance(exc, FileNotFoundError):
                    emit("error", "请检查本地语音模型路径")
                elif type(exc).__name__ == "PortAudioError":
                    emit("error", "无法录音，请检查麦克风和权限")
                else:
                    emit("error", "语音识别失败，请检查设备和模型")
            else:
                emit("error", "回复失败，请稍后重试")
            return
        try:
            if not stop.is_set() and payload.get("play", True):
                speak(reply, stop, emit, emotion=emotion, notify_start=bool(turn.scope))
        except Exception as exc:
            print(f"Playback unavailable: {type(exc).__name__}", file=sys.stderr)
            if not stop.is_set():
                emit("playback_failed")
        emit("done")

    # Bind a fresh event before submitting so that even a very early stop sticks.
    current = Turn()
    with ThreadPoolExecutor(max_workers=1) as worker:
        # Warm up independently so capture can start while models load.
        threading.Thread(target=preload, args=(recognizer, write), daemon=True).start()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                action, payload, scope = parse(line)
            except ValueError:
                write("error", "无效的语音指令")
                continue
            if action in ("stop", "cancel"):
                if current.scope == scope:
                    if action == "cancel":
                        current.cancel()
                    else:
                        current.stop.set()
                continue
            audio = None
            if scope and action == "reply":
                if scope != current.scope or (audio := current.take()) is None:
                    write("error", "录音已失效，请重新录制", scope)
                    continue
            if current.scope:
                current.cancel()
            current = Turn(scope)
            worker.submit(run, action, payload, current, audio)
            del audio
        current.stop.set()


def preload(load, emit):
    try:
        load()
    except Exception:
        # Retry on demand so the caller receives a contextual error.
        emit("unavailable", {"stage": "asr"})
    else:
        emit("ready", {"stage": "asr"})


if __name__ == "__main__":
    main()
