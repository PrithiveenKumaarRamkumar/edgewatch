"""Local HTTP API and live dashboard.

  GET  /                  dashboard (camera stream + AI panel, laid out like the original demo)
  GET  /stream.mjpg       annotated live frames (MJPEG)
  GET  /events            Server-Sent Events: the dashboard state, pushed ~4 times a second
  GET  /state             the same state as one JSON document
  GET  /status            fps, tracks, open incident, VLM state
  GET  /incidents         every incident of this run
  GET  /frame.jpg         latest annotated frame
  POST /ask    {"question": "Is the stove on?", "offsets": [-2, 0]}         free-form VLM answer
  POST /decide {"offsets": [-3, -1, 0]}                                      VLM + OpenJev typed answers
Binds to 127.0.0.1 by default; put it behind an authenticating proxy before exposing it.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .util import _json_default

DASHBOARD = Path(__file__).with_name("web") / "dashboard.html"
EMOTION_DASHBOARD = Path(__file__).with_name("web") / "emotion.html"


def serve(pipeline, host: str = "127.0.0.1", port: int = 8765, dashboard: Path | None = None) -> ThreadingHTTPServer:
    """dashboard: the page served at / (default web/dashboard.html; the emotion profile serves web/emotion.html)."""
    page = Path(dashboard) if dashboard else DASHBOARD

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, default=_json_default).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, page.read_bytes(), "text/html; charset=utf-8")
                if path == "/state":
                    return self._json(200, pipeline.state())
                if path == "/status":
                    return self._json(200, pipeline.status())
                if path == "/incidents":
                    incidents = getattr(pipeline, "incidents", None)
                    return self._json(200, [i.to_dict() for i in incidents.incidents] if incidents else [])
                if path == "/frame.jpg":
                    jpeg, _ = pipeline.wait_frame(-1, timeout=0.0)
                    if jpeg is None:
                        return self._json(503, {"detail": "no frame yet"})
                    return self._send(200, jpeg, "image/jpeg")
                if path == "/structure.jpg":  # the emotion profile's facial structure view
                    jpeg = pipeline.structure_frame() if hasattr(pipeline, "structure_frame") else None
                    if jpeg is None:
                        return self._json(404, {"detail": "structure view is off (emotion.structure.enabled)"})
                    return self._send(200, jpeg, "image/jpeg")
                if path == "/events":
                    return self._events()
                if path == "/stream.mjpg":
                    return self._mjpeg()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            self._json(404, {"detail": "not found"})

        def _events(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.close_connection = True
            while True:
                data = json.dumps(pipeline.state(), default=_json_default)
                self.wfile.write(f"data: {data}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.25)

        def _mjpeg(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            seq = -1
            while True:
                jpeg, seq = pipeline.wait_frame(seq, timeout=1.0)
                if jpeg is None:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            except ValueError:
                return self._json(400, {"detail": "body is not JSON"})
            try:
                if self.path == "/ask":
                    q = (body.get("question") or "").strip()
                    if not q:
                        return self._json(400, {"detail": "question is required"})
                    return self._json(200, pipeline.ask(q, body.get("offsets", [-2.0, 0.0])))
                if self.path == "/decide":
                    return self._json(200, pipeline.ask("decide", body.get("offsets", [-3.0, -1.0, 0.0]), decide=True))
            except Exception as e:
                return self._json(500, {"detail": f"{type(e).__name__}: {e}"})
            self._json(404, {"detail": "not found"})

    server = ThreadingHTTPServer((host, int(port)), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="api", daemon=True).start()
    return server
