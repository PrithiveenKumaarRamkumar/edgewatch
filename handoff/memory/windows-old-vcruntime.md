---
name: windows-old-vcruntime
description: "This PC (managed Win11, Surface Laptop 3) blocks unsigned .exe files and has a 2019 VC++ runtime that breaks PyTorch/onnxruntime; what works and what does not"
metadata:
  node_type: memory
  type: project
  originSessionId: 8df81990-27d4-4747-b42a-76441d5bd134
  modified: 2026-11-07T23:29:10.696Z
---

Machine: Surface Laptop 3, i7-1065G7 (4c/8t), 16 GB RAM, Intel Iris iGPU, no NVIDIA, no Docker, Python 3.14 only.

1. **Application control** (managed Windows 11 Enterprise) refuses unsigned executables with "Access is denied", wherever they live: llama.cpp release binaries (b12138 win-cpu-x64), pip console-script launchers (e.g. `.venv/Scripts/edgewatch.exe`), even Git Bash's `sort.exe`. Signed `python.exe` and DLLs loaded by it work. Use `python -m <pkg>`; run native tools on the Pi instead. Do not try to bypass the policy.
2. **VC++ runtime 14.24** in System32: no `msvcp140_atomic_wait.dll`, no `vcruntime140_threads.dll`. onnxruntime 1.31 segfaults on import and ctranslate2 crashes on model load — fixable per process by `ctypes.WinDLL`-preloading a newer msvcp140 copy (e.g. a venv's shapely.libs/msvcp140-*.dll, 14.44). PyTorch 2.15 cannot load at all (torch_cpu.dll needs vcruntime140_threads.dll; no copy exists on the machine). Only real fix: user/IT installs the current VC++ Redistributable (x64), which needs admin.

**TensorFlow (2026-11-07):** Python 3.12.10 now installed (user scope, `py -3.12`) alongside 3.14. TF 2.21 fails (its TFLite DLLs need vcruntime140_threads.dll); **TF 2.19.1 works if the 14.40 msvcp140 (`edgewatch/models/runtime/msvcp140.dll`) is ctypes-preloaded before import**. Long Paths are off: TF venvs must live at a short path (e.g. `C:\Users\ramkumar.pri\fv19`). OpenCV 5 dropped `cv2.data` Haar files — pin `opencv-python<5` for scripts that use them. Set PYTHONUTF8=1 (deepface logs emoji, cp1252 console crashes). Node 24 LTS also installed via winget user scope.

Other: no ffmpeg on PATH (pip `imageio-ffmpeg` provides one); Windows.Media.Ocr via PowerShell 5.1 works for OCR. The `onnx` package (1.23.2) loads fine, but in a process that also uses onnxruntime, preload the newer msvcp140 (edgewatch.winrt.ensure_msvc_runtime) BEFORE `import onnx`, or onnx pins the old DLL first.

**Why:** these cost long debugging detours twice.
**How to apply:** on this machine, prefer pure-Python/pip-DLL paths, `python -m` entry points, fake servers for tests; suggest the VC++ redistributable when PyTorch/onnxruntime fail. Related: [[eldercare-fall-camera]], [[edgewatch-project]].
