"""Benchmark harness: detector, VLM, decision layer (OpenJev / d1) and end-to-end replay."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path


def new_run_dir(settings, kind: str, out: str | Path | None = None) -> Path:
    if out:
        d = Path(out)
    else:
        d = settings.path(settings.pipeline.get("logging", {}).get("dir", "runs")) / f"{time.strftime('%Y%m%d-%H%M%S')}-{kind}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_manifest(run_dir: Path, kind: str, settings, bench_cfg: dict, extra: dict | None = None) -> None:
    import psutil

    info = {"kind": kind, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "python": platform.python_version(), "cpu_count": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "bench": bench_cfg,
            "pipeline": settings.pipeline, **(extra or {})}
    try:
        info["pi_model"] = Path("/proc/device-tree/model").read_text().strip("\x00\n")
    except OSError:
        pass
    (run_dir / "manifest.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
