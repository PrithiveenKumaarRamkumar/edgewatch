"""Windows only: let onnxruntime load on machines with an old Visual C++ runtime.

onnxruntime 1.31 crashes on import when System32's msvcp140.dll is older than 14.40 (the
std::mutex ABI change in VS 2022 17.10). Several wheels already ship a newer copy under a
mangled name (numpy.libs/msvcp140-<hash>.dll, ...). ensure_msvc_runtime() copies the newest one
to models/runtime/msvcp140.dll and loads it first, so the loader binds onnxruntime to it.

Installing the current Microsoft Visual C++ Redistributable (x64) is the real fix and makes this
a no-op. PyTorch needs more (vcruntime140_threads.dll) and cannot be fixed this way.
"""
from __future__ import annotations

import os
import re
import shutil
import site
import sys
from pathlib import Path

_MSVCP = re.compile(r"^msvcp140(-[0-9a-f]+)?\.dll$", re.I)
_loaded: list[str] | None = None


def dll_version(path: str) -> tuple[int, ...] | None:
    """File version of a Windows DLL via version.dll (no pywin32)."""
    if os.name != "nt" or not os.path.exists(path):
        return None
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
        _fields_ = [(n, wintypes.DWORD) for n in ("sig", "strucv", "ms", "ls", "pms", "pls", "mask", "flags",
                                                  "os", "type", "sub", "dms", "dls")]

    fi = ctypes.cast(ptr, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
    return (fi.ms >> 16, fi.ms & 0xFFFF, fi.ls >> 16, fi.ls & 0xFFFF)


def system_msvcp140() -> tuple[int, ...] | None:
    return dll_version(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "msvcp140.dll"))


def _site_dirs() -> list[Path]:
    dirs = [Path(p) for p in site.getsitepackages()]
    try:
        dirs.append(Path(site.getusersitepackages()))
    except Exception:
        pass
    return [d for d in dirs if d.exists()]


def find_newer_msvcp140(min_version=(14, 40)) -> tuple[tuple[int, ...], Path] | None:
    best = None
    for sp in _site_dirs():
        for libdir in list(sp.glob("*.libs")) + list(sp.glob("*/.libs")):
            for cand in libdir.iterdir():
                if _MSVCP.match(cand.name):
                    v = dll_version(str(cand))
                    if v and v >= min_version and (best is None or v > best[0]):
                        best = (v, cand)
    return best


def ensure_msvc_runtime(cache_dir: str | Path | None = None) -> list[str]:
    """Preload a usable msvcp140.dll if needed. Returns the DLLs loaded (empty when not needed)."""
    global _loaded
    if _loaded is not None:
        return _loaded
    _loaded = []
    if os.name != "nt":
        return _loaded
    import ctypes

    explicit = [p for p in os.environ.get("EDGEWATCH_PRELOAD_DLLS", "").split(os.pathsep) if p]
    if os.environ.get("EDGEWATCH_MSVCP140"):
        explicit.append(os.environ["EDGEWATCH_MSVCP140"])
    if explicit:
        for p in explicit:
            ctypes.WinDLL(os.path.abspath(p))
            _loaded.append(os.path.abspath(p))
        return _loaded
    sys_v = system_msvcp140()
    if sys_v is None or sys_v >= (14, 40):
        return _loaded
    found = find_newer_msvcp140()
    if found is None:
        print(f"[edgewatch] System32 msvcp140.dll is {'.'.join(map(str, sys_v))} (< 14.40) and no newer copy was found; "
              "onnxruntime may crash. Install the current Visual C++ Redistributable (x64).", file=sys.stderr)
        return _loaded
    if cache_dir is None:
        from .config import find_root

        cache_dir = find_root() / "models" / "runtime"
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "msvcp140.dll"
    if dll_version(str(target)) != found[0]:
        shutil.copyfile(found[1], target)
    ctypes.WinDLL(str(target))
    _loaded.append(str(target))
    return _loaded


def import_onnxruntime():
    """onnxruntime, made importable on old-runtime Windows machines first."""
    ensure_msvc_runtime()
    import onnxruntime

    return onnxruntime
