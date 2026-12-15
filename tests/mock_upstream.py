# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""Stdlib-only mock model upstream + failed-auth event sink for live proxy tests.

No third-party deps: these run anywhere the proxy runs.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class _Recorder:
    def __init__(self, name):
        self.name = name
        self.requests = []          # list of {path, body, headers}
        self._lock = threading.Lock()

    def add(self, entry):
        with self._lock:
            self.requests.append(entry)

    @property
    def count(self):
        with self._lock:
            return len(self.requests)

    def last_body(self):
        with self._lock:
            return self.requests[-1]["body"] if self.requests else None

    def clear(self):
        with self._lock:
            self.requests.clear()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence stderr chatter during tests
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8", "replace") if length else ""
        entry = {"path": self.path, "body": raw,
                 "headers": {k.lower(): v for k, v in self.headers.items()}}
        self.server.recorder.add(entry)

        if getattr(self.server, "respond_with_completion", False) and self.path.startswith("/v1/messages"):
            payload = {"id": "msg_mock", "type": "message", "role": "assistant", "model": "m",
                       "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                       "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1}}
        elif getattr(self.server, "respond_with_completion", False):
            payload = {
                "id": "chatcmpl-mock", "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop"}],
            }
        else:
            payload = {"ok": True}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start(recorder, respond_with_completion):
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    srv.recorder = recorder
    srv.respond_with_completion = respond_with_completion
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


class MockUpstream:
    """Stands in for LM Studio's /v1/chat/completions and records what the proxy forwarded."""

    def __init__(self):
        self.recorder = _Recorder("upstream")
        self._srv = None
        self._th = None

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self._srv.server_address[1]

    @property
    def count(self):
        return self.recorder.count

    def last_body(self):
        return self.recorder.last_body()

    def clear(self):
        self.recorder.clear()

    def start(self):
        self._srv, self._th = _start(self.recorder, respond_with_completion=True)
        return self

    def stop(self):
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()


class EventSink:
    """Stands in for the OTel/SIEM endpoint that receives failed-auth events."""

    def __init__(self):
        self.recorder = _Recorder("sink")
        self._srv = None
        self._th = None

    @property
    def url(self):
        return "http://127.0.0.1:%d/events" % self._srv.server_address[1]

    def start(self):
        self._srv, self._th = _start(self.recorder, respond_with_completion=False)
        return self

    def stop(self):
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()

    def events(self):
        out = []
        for r in self.recorder.requests:
            try:
                out.append(json.loads(r["body"]))
            except Exception:  # noqa: BLE001
                out.append({"_unparsed": r["body"]})
        return out
