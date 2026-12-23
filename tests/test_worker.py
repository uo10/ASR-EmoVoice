"""Offline checks for the speech worker protocol."""

import io
import json
import sys

from interaction import speech, worker


def test_worker_preserves_early_stop_and_separates_logs(monkeypatch):
    def record(stop, emit):
        print("model progress")
        assert stop.wait(2)
        emit("review", [{"text": "你好"}])

    output = io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO('[ "record", {} ]\n[ "stop", {} ]\n'))
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setattr(speech, "record", record)
    monkeypatch.setattr(worker, "preload", lambda load, emit: None)
    worker.main()
    assert json.loads(output.getvalue()) == ["review", [{"text": "你好"}]]
