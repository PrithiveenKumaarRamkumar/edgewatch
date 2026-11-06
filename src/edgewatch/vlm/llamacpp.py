"""llama.cpp's llama-server: process management and an OpenAI-style multimodal client.

The client also talks to edgewatch's Liquid ONNX server, which speaks the same API and
returns the same `timings` fields, so both runtimes are measured identically.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

from ..util import data_url
from .base import VLMResult


def physical_cores() -> int:
    try:
        import psutil

        return psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except Exception:
        return os.cpu_count() or 4


def find_binary(bin_dir: Path, name: str) -> Path | None:
    exe = name + (".exe" if sys.platform == "win32" else "")
    for cand in (bin_dir / exe, bin_dir / "bin" / exe):
        if cand.exists():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


class ManagedServer:
    """A local inference server subprocess with a /health endpoint."""

    def __init__(self, cmd: list[str], base_url: str, log_path: Path | None = None, env: dict | None = None,
                 name: str = "server"):
        self.cmd = [str(c) for c in cmd]
        self.base_url = base_url.rstrip("/")
        self.log_path = log_path
        self.env = env
        self.name = name
        self.proc: subprocess.Popen | None = None
        self.load_s: float | None = None
        self._log = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    def start(self, timeout_s: float = 600) -> float:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "ab")
        env = dict(os.environ, **(self.env or {}))
        t0 = time.perf_counter()
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=self._log or subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                         env=env)
        except PermissionError as e:  # e.g. Windows application control refusing an unsigned binary
            if self._log:
                self._log.close()
            raise RuntimeError(f"{self.name}: not allowed to run {self.cmd[0]} ({e}); on locked-down machines "
                               f"use an in-process backend (backend: ort)") from e
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited with code {self.proc.returncode}; see {self.log_path}")
            try:
                r = httpx.get(self.base_url + "/health", timeout=2.0)
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.perf_counter() - t0 > timeout_s:
                self.stop()
                raise TimeoutError(f"{self.name} not healthy after {timeout_s:.0f}s; see {self.log_path}")
            time.sleep(0.25)
        self.load_s = time.perf_counter() - t0
        return self.load_s

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log:
            self._log.close()
            self._log = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def llama_server_cmd(server_bin: Path, gguf: Path, mmproj: Path | None, port: int, host: str = "127.0.0.1",
                     ctx: int = 4096, threads: int | None = None, extra: list[str] | None = None) -> list[str]:
    cmd = [str(server_bin), "-m", str(gguf), "--host", host, "--port", str(port), "-c", str(ctx),
           "-t", str(threads or max(1, physical_cores() - 1)), "--parallel", "1"]
    if mmproj:
        cmd += ["--mmproj", str(mmproj)]
    return cmd + list(extra or [])


class OpenAIStyleVLM:
    """Client for llama-server (and edgewatch's Liquid ONNX server)."""

    def __init__(self, base_url: str, name: str, stream: bool = True, timeout_s: float = 600,
                 cache_prompt: bool | None = None, json_mode: str = "schema"):
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.stream = stream
        self.cache_prompt = cache_prompt
        self.json_mode = json_mode  # "schema" (grammar-constrained) or "prompt" (instructions only)
        self._http = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))

    def chat(self, images: list[bytes], prompt: str, system: str | None = None, max_tokens: int = 96,
             temperature: float = 0.1, json_schema: dict | None = None, seed: int = 0,
             should_stop=None) -> VLMResult:
        content = [{"type": "image_url", "image_url": {"url": data_url(img)}} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body: dict = {"model": self.name, "messages": messages, "max_tokens": int(max_tokens),
                      "temperature": float(temperature), "seed": int(seed), "stream": self.stream}
        if self.cache_prompt is not None:
            body["cache_prompt"] = bool(self.cache_prompt)
        if json_schema is not None and self.json_mode == "schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema}}
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        t0 = time.perf_counter()
        try:
            res = self._stream(body, t0, should_stop) if self.stream else self._plain(body)
        except (httpx.HTTPError, ValueError, KeyError) as e:
            return VLMResult("", self.name, (time.perf_counter() - t0) * 1e3, n_images=len(images),
                             error=f"{type(e).__name__}: {e}")
        res.total_ms = (time.perf_counter() - t0) * 1e3
        res.n_images = len(images)
        return res

    def _plain(self, body: dict) -> VLMResult:
        r = self._http.post(self.base_url + "/v1/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        return _with_timings(VLMResult(text, self.name, 0.0, raw=data), data)

    def _stream(self, body: dict, t0: float, should_stop=None) -> VLMResult:
        parts: list[str] = []
        ttft = None
        last: dict = {}
        preempted = False
        with self._http.stream("POST", self.base_url + "/v1/chat/completions", json=body) as r:
            if r.status_code >= 400:
                r.read()
                raise httpx.HTTPStatusError(f"HTTP {r.status_code}: {r.text[:300]}", request=r.request, response=r)
            for line in r.iter_lines():
                if should_stop is not None and should_stop():
                    preempted = True  # closing the stream makes llama-server cancel the generation
                    break
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                for ch in chunk.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1e3
                        parts.append(piece)
                if "timings" in chunk or "usage" in chunk:
                    last = {**last, **{k: chunk[k] for k in ("timings", "usage") if k in chunk}}
        res = _with_timings(VLMResult("".join(parts), self.name, 0.0, ttft_ms=ttft, raw=last), last)
        res.stages["preempted"] = preempted
        return res

    def close(self) -> None:
        self._http.close()


def _with_timings(res: VLMResult, data: dict) -> VLMResult:
    t = data.get("timings") or {}
    u = data.get("usage") or {}
    res.prompt_tokens = t.get("prompt_n", u.get("prompt_tokens"))
    res.prompt_ms = t.get("prompt_ms")
    res.completion_tokens = t.get("predicted_n", u.get("completion_tokens"))
    res.gen_ms = t.get("predicted_ms")
    res.gen_tok_s = t.get("predicted_per_second")
    if res.ttft_ms is None and res.prompt_ms is not None:
        res.ttft_ms = res.prompt_ms
    return res
