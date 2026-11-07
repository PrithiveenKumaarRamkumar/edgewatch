"""`edgewatch doctor`: check everything the pipeline and the benchmark need, and say how to fix it."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

OK, WARN, FAIL = "ok  ", "warn", "FAIL"


def _dll_version(path: str) -> tuple[int, ...] | None:
    """File version of a Windows DLL via version.dll (no pywin32)."""
    import ctypes
    from ctypes import wintypes

    ver = ctypes.WinDLL("version")
    size = ver.GetFileVersionInfoSizeW(path, None)
    if not size:
        return None
    buf = ctypes.create_string_buffer(size)
    if not ver.GetFileVersionInfoW(path, 0, size, buf):
        return None
    ptr, ln = ctypes.c_void_p(), wintypes.UINT()
    if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(ln)):
        return None

    class VS_FIXEDFILEINFO(ctypes.Structure):
        _fields_ = [(n, wintypes.DWORD) for n in ("sig", "strucv", "ms", "ls", "pms", "pls", "mask", "flags", "os",
                                                  "type", "sub", "dms", "dls")]

    fi = ctypes.cast(ptr, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
    return (fi.ms >> 16, fi.ms & 0xFFFF, fi.ls >> 16, fi.ls & 0xFFFF)


def run(settings) -> int:
    rows: list[tuple[str, str, str]] = []

    def add(status, what, note=""):
        rows.append((status, what, note))

    add(OK, f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    try:
        import cv2

        add(OK, f"opencv {cv2.__version__}")
    except Exception as e:
        add(FAIL, "opencv", f"{e}; Pi: sudo apt install python3-opencv; elsewhere: pip install -e .[cv]")

    if sys.platform == "win32":
        v = _dll_version(r"C:\Windows\System32\msvcp140.dll")
        missing = [d for d in ("msvcp140_atomic_wait.dll", "vcruntime140_threads.dll")
                   if not Path(r"C:\Windows\System32", d).exists()]
        if (v and v < (14, 40)) or missing:
            add(WARN, f"Visual C++ runtime {'.'.join(map(str, v)) if v else '?'}"
                + (f", missing {', '.join(missing)}" if missing else ""),
                "too old for current PyTorch (OpenJev's Verdict/Laya, liquidonnx) and onnxruntime. Install the "
                "current Microsoft Visual C++ Redistributable (x64); needs admin")
        elif v:
            add(OK, f"Visual C++ runtime {'.'.join(map(str, v))}")

    try:
        from .winrt import ensure_msvc_runtime, import_onnxruntime

        pre = ensure_msvc_runtime()
        ort = import_onnxruntime()
        add(OK, f"onnxruntime {ort.__version__}", "newer msvcp140.dll preloaded from models/runtime" if pre else "")
    except ImportError:
        add(WARN, "onnxruntime", "not installed: pip install -e .[local] (CPU-only machines: detector + LFM2.5-VL)")

    from .camera import picamera2_available

    add(OK if picamera2_available() else WARN, "picamera2 camera", "" if picamera2_available() else
        "not found (fine off the Pi; USB/RTSP/files use OpenCV)")

    from .perception.hailo_detector import hailo_architecture, hailo_available

    arch = hailo_architecture() if hailo_available() else None
    if hailo_available():
        add(OK if arch else WARN, f"hailo_platform importable, device {arch or 'not identified'}",
            "" if arch else "hailortcli fw-control identify failed: is the HAT seated and the driver loaded?")
    else:
        add(WARN, "hailo_platform", "not importable: AI HAT+ -> apt install hailo-all; AI HAT+ 2 -> apt install "
            "hailo-h10-all; then a --system-site-packages venv")
    det = settings.pipeline.get("detector", {})
    model = det.get("model", "yolov8n")
    if arch:
        from .perception import default_hef_path

        hef = settings.path(det["hef"]) if det.get("hef") else default_hef_path(settings, model, arch)
        add(OK if hef.exists() else FAIL, f"HEF {hef.relative_to(settings.root) if hef.is_relative_to(settings.root) else hef}",
            "" if hef.exists() else f"edgewatch models download-hef --model {model}")
        sysmodels = Path("/usr/share/hailo-models")
        if sysmodels.exists():
            add(OK, f"system HEFs: {', '.join(sorted(p.name for p in sysmodels.glob('*.hef'))[:8])}")
    onnx = settings.path(det.get("onnx", "models/yolo/yolov8n.onnx"))
    add(OK if onnx.exists() else WARN, f"CPU detector {onnx.name}", "" if onnx.exists() else "edgewatch models download-onnx")

    from .vlm.llamacpp import find_binary

    lbin = find_binary(settings.path(settings.models.get("llamacpp", {}).get("bin_dir", "bin")), "llama-server")
    if lbin:
        try:
            out = subprocess.run([str(lbin), "--version"], capture_output=True, text=True, timeout=30)
            line = (out.stdout + out.stderr).strip().splitlines()
            ok = out.returncode == 0
            add(OK if ok else FAIL, f"llama-server {line[0] if line else ''}".strip(),
                "" if ok else f"exit code {out.returncode} (on Windows this is often the old msvcp140.dll)")
        except PermissionError as e:
            add(FAIL, "llama-server", f"{e}: blocked by this machine's application control (common on managed "
                "Windows). Run the VLMs on the Pi, or ask IT to allow llama.cpp")
        except Exception as e:
            add(FAIL, "llama-server", str(e))
    else:
        add(FAIL, "llama-server", "Pi: scripts/build_llamacpp.sh; Windows: scripts/setup_dev.ps1")

    from .models import vlm_status

    for r in vlm_status(settings):
        add(OK if r["present"] else WARN, f"VLM {r['name']} ({r['backend']}, {r['quant']})",
            f"{r['size_mb']} MB" if r["present"] else r["hint"])

    ecfg = settings.pipeline.get("emotion")
    if ecfg:  # configs/emotion.yaml
        import cv2

        from .emotion.faces import MODEL_FILES, model_path

        d = settings.path(ecfg.get("models_dir", "models/emotion"))
        for key in ("emotion", "yunet") if ecfg.get("detector", "yunet") == "yunet" else ("emotion", "haar_face", "haar_eye"):
            p = model_path(d, key)
            add(OK if p.exists() else FAIL, f"emotion model {MODEL_FILES[key][0]}",
                f"{p.stat().st_size / 1e6:.2f} MB" if p.exists() else "python -m edgewatch emotion install")
        if ecfg.get("detector") == "haar" and not hasattr(cv2, "CascadeClassifier"):
            add(FAIL, "OpenCV Haar cascades", "OpenCV 5 needs opencv-contrib-python-headless for detector: haar")

    lcfg = settings.pipeline.get("laya", {}) or {}
    if lcfg.get("enabled"):
        from .decision.laya import MODEL_FILES
        from .models import decider_spec

        try:
            spec = decider_spec(settings, lcfg.get("model", "laya-en-int8"))
            graph = settings.path(spec["model_dir"]) / MODEL_FILES.get(spec.get("precision", "int8"), "model_int8.onnx")
            add(OK if graph.exists() else FAIL, f"Laya {spec['name']} (in-process)",
                f"{graph.stat().st_size / 1e6:.0f} MB" if graph.exists() else "python -m edgewatch laya install")
        except KeyError as e:
            add(FAIL, "Laya", str(e))

    j = settings.pipeline.get("openjev", {})
    url = j.get("base_url", "http://127.0.0.1:8080")
    try:
        models = httpx.get(url + "/v1/models", timeout=3).json().get("models", [])
        add(OK, f"OpenJev at {url}", ", ".join(m.get("name", "?") for m in models))
    except Exception:
        add(WARN if not j.get("enabled", True) else FAIL, f"OpenJev at {url}",
            "not reachable: edgewatch openjev install && edgewatch openjev run")

    for venv in (".venv-openjev", settings.models.get("liquid", {}).get("venv", ".venv-liquid")):
        p = settings.path(venv)
        add(OK if p.exists() else WARN, f"{venv}", "" if p.exists() else "optional; see `edgewatch openjev|liquid install`")
    add(OK if shutil.which("git") else WARN, "git", "" if shutil.which("git") else "needed by the installers")

    width = max(len(w) for _, w, _ in rows)
    for status, what, note in rows:
        print(f"[{status}] {what:<{width}}  {note}")
    return 1 if any(s == FAIL for s, _, _ in rows) else 0
