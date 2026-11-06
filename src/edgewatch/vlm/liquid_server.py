#!/usr/bin/env python3
"""Local HTTP server for Liquid AI ONNX models (Liquid4All/onnx-export), run inside .venv-liquid.

Standalone on purpose: it imports only the standard library and liquidonnx, so it runs in the
Liquid venv (PyTorch, transformers >= 5.17, onnxruntime-genai) without edgewatch installed there.

  --mode vl : an LFM2.5-VL export folder on onnxruntime-genai, behind POST /v1/chat/completions
              (OpenAI messages with image_url data URLs). Responses carry llama.cpp-style
              `timings`, so edgewatch measures it exactly like llama-server.
  --mode d1 : a d1 ONNX folder behind the Jev / OpenJev wire API, POST /v1/systemone
              ({state, model, questions, images}); request images become d1 media. Responses
              carry a Server-Timing header like OpenJev's.

Example:
  .venv-liquid/bin/python src/edgewatch/vlm/liquid_server.py --mode vl \
      --model models/onnx/LFM2.5-VL-1.6B-ONNX --precision q4 --port 8180
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def preload_windows_runtime() -> None:
    """Windows with a Visual C++ runtime older than 14.40 crashes onnxruntime and PyTorch. Preloading
    newer copies (EDGEWATCH_PRELOAD_DLLS, os.pathsep-separated, or EDGEWATCH_MSVCP140) makes the loader
    bind to them. Installing the current Visual C++ Redistributable is the real fix."""
    dlls = [p for p in os.environ.get("EDGEWATCH_PRELOAD_DLLS", "").split(os.pathsep) if p]
    if os.environ.get("EDGEWATCH_MSVCP140"):
        dlls.append(os.environ["EDGEWATCH_MSVCP140"])
    if os.name == "nt" and dlls:
        import ctypes

        for dll in dlls:
            ctypes.WinDLL(os.path.abspath(dll))


class VLBackend:
    def __init__(self, model_dir: str, precision: str | None, ep: str):
        from liquidonnx.lfm2_vl.infer import VLChat

        self.name = f"{pathlib.Path(model_dir).name}:{precision or 'default'}"
        self.chat = VLChat(pathlib.Path(model_dir), precision, ep)
        self.lock = threading.Lock()

    def complete(self, body: dict) -> dict:
        from liquidonnx.genai_runtime import generate
        from liquidonnx.lfm2.infer import template_messages
        from liquidonnx.lfm2_vl.infer import message_images

        max_new = int(body.get("max_tokens") or 128)
        with self.lock:  # one generation at a time: it uses every core
            t0 = time.perf_counter()
            messages = template_messages(body["messages"], join_text=False)
            images = message_images(messages)
            prompt = self.chat.processor.hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.chat.processor(prompt, images)
            prompt_len = int(inputs["input_ids"].as_numpy().shape[-1])
            t_pre = time.perf_counter()
            first: list[float | None] = [None]

            def on_step(_generator):
                if first[0] is None:
                    first[0] = time.perf_counter()

            gen = generate(self.chat.model, inputs, max_new, on_step)
            t_end = time.perf_counter()
            tokens = gen.get_sequence(0)[prompt_len:]
            text = self.chat.tokenizer.decode(tokens)
        n = int(len(tokens))
        t_first = first[0] or t_end
        gen_ms = (t_end - t_first) * 1e3
        return {
            "object": "chat.completion", "model": self.name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_len, "completion_tokens": n, "total_tokens": prompt_len + n},
            "timings": {"prompt_n": prompt_len, "prompt_ms": (t_first - t0) * 1e3,
                        "preprocess_ms": (t_pre - t0) * 1e3, "predicted_n": n, "predicted_ms": gen_ms,
                        "predicted_per_second": (n - 1) / (gen_ms / 1e3) if n > 1 and gen_ms > 0 else None},
        }


class D1Backend:
    def __init__(self, model_dir: str, precision: str | None, ep: str):
        from liquidonnx.d1.session import load

        self.name = f"d1:{pathlib.Path(model_dir).name}:{precision or 'default'}"
        self.model = load(model_dir, precision, None if ep == "auto" else ep)
        self.lock = threading.Lock()

    def systemone(self, body: dict) -> tuple[dict, float]:
        media, tmp = [], []
        try:
            for im in body.get("images") or []:
                if isinstance(im, str):
                    head, _, data = im.partition(",")
                    ext = ".png" if "png" in head else ".webp" if "webp" in head else ".jpg"
                else:
                    data, ext = im["base64"], ".png" if "png" in im.get("content_type", "") else ".jpg"
                f = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
                f.write(base64.b64decode(data))
                f.close()
                tmp.append(f.name)
                media.append({"type": "image", "path": f.name})
            with self.lock:
                t0 = time.perf_counter()
                out = self.model.system_one(body.get("state"), body["questions"], media or None)
                model_ms = (time.perf_counter() - t0) * 1e3
        finally:
            for p in tmp:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        return {"model": self.name, "answers": out.get("answers", out), "usage": out.get("usage", {})}, model_ms


def make_handler(backend, mode: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "edgewatch-liquid/1"

        def log_message(self, fmt, *args):
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

        def _send(self, status: int, obj: dict, headers: dict | None = None):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._send(200, {"models": [{"name": backend.name}], "data": [{"id": backend.name}]})
            self._send(404, {"detail": "not found"})

        def do_POST(self):
            t0 = time.perf_counter()
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            except ValueError:
                return self._send(400, {"detail": "body is not JSON"})
            try:
                if mode == "vl" and self.path == "/v1/chat/completions":
                    return self._send(200, backend.complete(body))
                if mode == "d1" and self.path == "/v1/systemone":
                    result, model_ms = backend.systemone(body)
                    total = (time.perf_counter() - t0) * 1e3
                    timing = f"model;dur={model_ms:.1f}, server;dur={max(0.0, total - model_ms):.1f}, total;dur={total:.1f}"
                    return self._send(200, result, {"server-timing": timing})
            except KeyError as e:
                return self._send(400, {"detail": f"missing field {e}"})
            except Exception as e:  # report, keep serving
                return self._send(500, {"detail": f"{type(e).__name__}: {e}"})
            self._send(404, {"detail": f"{self.path} is not served in {mode} mode"})

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["vl", "d1"], required=True)
    p.add_argument("--model", required=True, help="export folder")
    p.add_argument("--precision", default=None, help="q4, q8, fp16 ... (default: the export's own)")
    p.add_argument("--ep", default="cpu", help="cpu | cuda | auto (d1)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8180)
    args = p.parse_args()
    preload_windows_runtime()
    backend = (VLBackend if args.mode == "vl" else D1Backend)(args.model, args.precision, args.ep)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend, args.mode))
    print(f"liquid_server {args.mode} {backend.name} on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
