"""Local HTTP API for on-demand questions about the live camera.

  GET  /status            fps, tracks, open incident, VLM state
  GET  /incidents         every incident of this run
  GET  /frame.jpg         latest buffered frame
  POST /ask    {"question": "Is the stove on?", "offsets": [-2, 0]}         free-form VLM answer
  POST /decide {"offsets": [-3, -1, 0]}                                      VLM + OpenJev typed answers
Binds to 127.0.0.1 by default; put it behind an authenticating proxy before exposing it.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def serve(pipeline, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, status: int, obj) -> None:
            data = json.dumps(obj, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/status":
                return self._json(200, pipeline.status())
            if self.path == "/incidents":
                return self._json(200, [i.to_dict() for i in pipeline.incidents.incidents])
            if self.path.startswith("/frame.jpg"):
                f = pipeline.buffer.latest()
                if f is None:
                    return self._json(503, {"detail": "no frame yet"})
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(f.jpeg)))
                self.end_headers()
                self.wfile.write(f.jpeg)
                return
            self._json(404, {"detail": "not found"})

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
    threading.Thread(target=server.serve_forever, name="api", daemon=True).start()
    return server
