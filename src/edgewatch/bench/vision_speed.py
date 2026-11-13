"""Timing and memory helpers for the vision benchmark. Every model is measured by `measure`, which runs
`vision_worker` in a fresh Python process, so one model's imports and allocations never colour another's."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from ..emotion.catalog import DETECTORS


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "mean_ms": float(a.mean())}


def time_calls(fn, warmup: int = 20, min_runs: int = 200, min_seconds: float = 5.0, max_seconds: float = 60.0,
               clock=time.perf_counter) -> dict:
    """Call fn() `warmup` times untimed, then until (n >= min_runs and elapsed >= min_seconds) or
    elapsed >= max_seconds. Returns {n, p50_ms, p95_ms, mean_ms}."""
    for _ in range(int(warmup)):
        fn()
    ms: list[float] = []
    start = clock()
    while True:
        t0 = clock()
        fn()
        t1 = clock()
        ms.append((t1 - t0) * 1e3)
        elapsed = t1 - start
        if (len(ms) >= min_runs and elapsed >= min_seconds - 1e-9) or elapsed >= max_seconds:
            break
    return stats(ms)


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 1e6


def vmhwm_mb(status: str) -> float | None:
    """VmHWM (kB) from the text of a Linux /proc/<pid>/status, in MB; None when the line is absent."""
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024 / 1e6
    return None


def peak_rss_mb(platform: str | None = None, status_path: str | Path = "/proc/self/status") -> float | None:
    """The OS's own peak resident size for this process, or None where it has no such figure. On Linux it is VmHWM,
    not ru_maxrss: exec carries the parent's ru_maxrss into the child, so a fresh worker would look at least as large
    as the benchmark process that started it, while VmHWM starts fresh at exec."""
    platform = platform or sys.platform
    if platform == "win32":
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        return peak / 1e6 if peak else None
    if platform.startswith("linux"):
        try:
            return vmhwm_mb(Path(status_path).read_text())
        except (OSError, ValueError):
            return None
    try:
        import resource
    except ImportError:
        return None
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / 1e6 if platform == "darwin" else ru * 1024 / 1e6  # macOS: bytes; the BSDs: KiB


def count_params(path: Path) -> int | None:
    """The sum of an ONNX file's initializer sizes; None for any other file."""
    path = Path(path)
    if path.suffix.lower() != ".onnx":
        return None
    from .. import winrt

    winrt.ensure_msvc_runtime()
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return int(sum(int(np.prod(t.dims)) if t.dims else 1 for t in model.graph.initializer))


def detector_ecfg(key: str, max_side: int | None, threads: int | None) -> dict:
    """The emotion config make_detector needs for a DETECTORS key."""
    spec = DETECTORS[key]
    ecfg: dict = {"detector": spec.kind, "detect_max_side": max_side, "detector_threads": threads}
    if spec.kind == "yunet":
        ecfg["yunet_model"] = spec.file.name
    return ecfg


def measure(job: dict, timeout_s: float = 600) -> dict:
    """Run one job in a fresh process and return the worker's last JSON line, or {"error": ...}. The child's output
    is decoded as UTF-8 with replacement characters, so a stray byte can never raise here."""
    cmd = [sys.executable, "-m", "edgewatch.bench.vision_worker", json.dumps(job)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout_s} s"}
    for line in reversed(p.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return {"error": p.stderr.strip()[-1000:] or f"worker exited {p.returncode} with no output"}
