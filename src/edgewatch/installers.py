"""Isolated environments for the heavier companions, kept out of the main venv on purpose:

  .venv-openjev  OpenJev (razorback16/openjev, pinned) with a CPU encoder backend: verdict or laya
  .venv-liquid   Liquid4All/onnx-export (pinned): LFM2.5-VL ONNX export/inference and d1

Both pull PyTorch and recent transformers, which would fight Raspberry Pi OS's system numpy and
picamera2 in the main --system-site-packages venv.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

from .models import python_exe

# Windows with a Visual C++ runtime older than 14.40 (no msvcp140_atomic_wait.dll, old msvcp140.dll)
# cannot load current PyTorch / onnxruntime. Real fix: install the current VC++ Redistributable (x64).
# Stopgap without admin: EDGEWATCH_PRELOAD_DLLS="C:\rt\msvcp140.dll;C:\rt\msvcp140_atomic_wait.dll"
# (newer copies, loaded in order before anything else; EDGEWATCH_MSVCP140 is the one-DLL form).
PRELOAD = ("import os\n"
           "dlls = [p for p in os.environ.get('EDGEWATCH_PRELOAD_DLLS', '').split(os.pathsep) if p]\n"
           "dlls += [os.environ['EDGEWATCH_MSVCP140']] if os.environ.get('EDGEWATCH_MSVCP140') else []\n"
           "if os.name == 'nt' and dlls:\n"
           "    import ctypes\n"
           "    for d in dlls: ctypes.WinDLL(os.path.abspath(d))\n")

OPENJEV_REPO = "https://github.com/razorback16/openjev"
OPENJEV_COMMIT = "b4339c640f5331ef75098637d1be2c787715ee88"  # 2026-10-12, OpenJev 0.7.2
OPENJEV_BACKENDS = ("verdict", "laya")


def _run(cmd, **kw) -> None:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def _venv(path: Path, min_python: tuple[int, int]) -> Path:
    if sys.version_info[:2] < min_python:
        raise RuntimeError(f"Python {'.'.join(map(str, min_python))}+ needed, this is {platform.python_version()}")
    py = python_exe(path)
    if not py.exists():
        _run([sys.executable, "-m", "venv", path])
        _run([py, "-m", "pip", "install", "--upgrade", "pip"])
    return py


def _checkout(repo: str, commit: str, dest: Path) -> Path:
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--filter=blob:none", repo, dest])
    _run(["git", "-C", dest, "fetch", "--depth", "1", "origin", commit])
    _run(["git", "-C", dest, "checkout", "--quiet", commit])
    return dest


def _torch_cpu(py: Path) -> None:
    """CPU-only PyTorch: the CPU wheel index on x86-64; PyPI's aarch64 wheels are CPU builds already."""
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        _run([py, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    else:
        _run([py, "-m", "pip", "install", "torch"])


def install_openjev(root: Path, backend: str = "verdict") -> Path:
    if backend not in OPENJEV_BACKENDS:
        raise ValueError(f"CPU backends are {OPENJEV_BACKENDS}; the DiffusionGemma/Clef backends need a 24 GB+ "
                         "NVIDIA GPU: run OpenJev's docker image there and point openjev.base_url at it")
    py = _venv(root / ".venv-openjev", (3, 10))
    src = _checkout(OPENJEV_REPO, OPENJEV_COMMIT, root / "third_party" / "openjev")
    _torch_cpu(py)
    _run([py, "-m", "pip", "install", "-e", f"{src}[{backend}]"])
    print(f"OpenJev installed. Start it with: edgewatch openjev run --backend {backend}")
    return py


def openjev_command(root: Path, backend: str = "verdict", host: str = "127.0.0.1", port: int = 8080) -> tuple[list, dict]:
    py = python_exe(root / ".venv-openjev")
    if not py.exists():
        raise FileNotFoundError("OpenJev is not installed: edgewatch openjev install")
    env = dict(os.environ, OPENJEV_BACKEND=backend, OPENJEV_DEVICE=os.environ.get("OPENJEV_DEVICE", "cpu"),
               OPENJEV_HOST=host, OPENJEV_PORT=str(port))
    env.setdefault("HF_HOME", str(root / "models" / "hf"))  # keep the encoder weights inside the project
    launcher = PRELOAD + "import runpy\nrunpy.run_module('openjev', run_name='__main__', alter_sys=True)\n"
    return [str(py), "-c", launcher], env


def install_liquid(root: Path, liquid_cfg: dict) -> Path:
    py = _venv(root / liquid_cfg.get("venv", ".venv-liquid"), (3, 12))
    src = _checkout(liquid_cfg["repo"], liquid_cfg["commit"], root / "third_party" / "onnx-export")
    _torch_cpu(py)
    _run([py, "-m", "pip", "install", "-e", src])
    print("Liquid onnx-export installed (liquidonnx). Next: edgewatch liquid export-vl --precision q4 q8")
    return py


def export_lfm25_vl(root: Path, liquid_cfg: dict, precisions: list[str], out_base: Path,
                    name: str = "LFM2.5-VL-1.6B-ONNX", checkpoint: str = "LiquidAI/LFM2.5-VL-1.6B",
                    keep_fp32: bool = False) -> Path:
    """lfm2-vl-export writes an onnxruntime-genai folder at <out_base>/exports/<name> (the exporter
    always adds the exports/ level). Every run also writes the 4.7 GB fp32 decoder, deleted afterwards
    unless keep_fp32 (needed only to add precisions later with --skip-export)."""
    py = python_exe(root / liquid_cfg.get("venv", ".venv-liquid"))
    if not py.exists():
        raise FileNotFoundError(f"{py} missing: edgewatch liquid install")
    out_base.mkdir(parents=True, exist_ok=True)
    # through python rather than the lfm2-vl-export console script: pip's .exe launchers can be blocked
    # by Windows application control, and the old-msvcp140 preload has to happen before onnxruntime loads
    launcher = PRELOAD + "import sys\nfrom liquidonnx.lfm2_vl.export import main\nsys.argv[0] = 'lfm2-vl-export'\nmain()\n"
    _run([py, "-c", launcher, checkpoint, "--precision", *precisions, "--output-dir", out_base, "--output-name", name])
    out_dir = out_base / "exports" / name
    if not keep_fp32:
        for f in (out_dir / "onnx").glob("decoder.onnx*"):
            print(f"  removing fp32 decoder file {f.name} ({f.stat().st_size / 1e9:.1f} GB)")
            f.unlink()
    return out_dir
