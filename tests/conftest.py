from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from edgewatch.config import Settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings() -> Settings:
    return Settings.load(root=ROOT)


class _Server:
    def __init__(self, handler_cls):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _json_reply(h: BaseHTTPRequestHandler, status: int, obj, headers=None):
    data = json.dumps(obj).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(data)))
    for k, v in (headers or {}).items():
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(data)


@pytest.fixture
def fake_openjev():
    """Answers like OpenJev's encoder backends (shapes from openjev/engine.py)."""
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/health":
                return _json_reply(self, 200, {"status": "ok"})
            if self.path == "/v1/models":
                return _json_reply(self, 200, {"models": [{"name": "verdict-1.4"}]})
            _json_reply(self, 404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if body.get("model") not in ("jev-latest", "verdict-1.4"):
                return _json_reply(self, 400, {"detail": {"error_type": "api_usage_error", "message": f"Unknown model: {body.get('model')}"}})
            answers = {}
            floor = "floor" in str(body["state"]).lower()
            for qid, q in body["questions"].items():
                if q["type"] == "noul":
                    answers[qid] = {"type": "noul", "noul": 0.9 if floor else 0.1}
                elif q["type"] == "choice":
                    opts = list(q["criteria"])
                    top = "lying" if floor and "lying" in opts else opts[0]
                    probs = {o: (0.7 if o == top else 0.3 / (len(opts) - 1)) for o in opts}
                    answers[qid] = {"type": "choice", "choice": top, "probabilities": probs, "confidence": 0.5}
                else:
                    n = len(q["criteria"])
                    probs = {str(i): 1.0 / n for i in range(n)}
                    answers[qid] = {"type": "score", "score": (n - 1) / 2, "legend": {str(i): c for i, c in enumerate(q["criteria"])},
                                    "probabilities": probs, "confidence": 0.0}
            _json_reply(self, 200, {"model": "verdict-1.4", "answers": answers, "usage": {"input_tokens": 123, "output_tokens": 0}},
                        {"server-timing": "model;dur=41.2, server;dur=2.8, total;dur=44.0"})

    s = _Server(H)
    s.calls = calls
    yield s
    s.close()


@pytest.fixture
def fake_llama():
    """Mimics llama-server's /v1/chat/completions, streaming and not, with `timings`."""
    calls = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            _json_reply(self, 200 if self.path == "/health" else 404, {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            timings = {"prompt_n": 812, "prompt_ms": 1500.0, "predicted_n": 3, "predicted_ms": 300.0, "predicted_per_second": 10.0}
            text = '{"fell": true}' if body.get("response_format") else "A person lies on the floor."
            if not body.get("stream"):
                return _json_reply(self, 200, {"choices": [{"message": {"content": text}}], "timings": timings,
                                               "usage": {"prompt_tokens": 812, "completion_tokens": 3}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = text.split(" ")
            try:
                for i, w in enumerate(words):
                    chunk = {"choices": [{"delta": {"content": w + (" " if i < len(words) - 1 else "")}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'timings': timings})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the client stopped reading (preemption)

    s = _Server(H)
    s.calls = calls
    yield s
    s.close()
