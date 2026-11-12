---
name: second-laptop
description: "The second laptop (used 2026-11-10 to 12) — Surface Laptop 3 like the first laptop; application control still blocks unsigned .exe (llama.cpp, launchers); /codex:review blocked, /codex:adversarial-review ran only on a small diff; PyTorch 2.15 CPU works; 4-thread speed halves after ~20 s (15 W limit); measured speeds"
metadata:
  type: project
---

**This note describes the second laptop, not the machine reading it.** Survey the new machine yourself (prompt.txt, step 3) and write its own note; keep this one for comparing numbers.

Surveyed 2026-11-10. Microsoft Surface Laptop 3, i7-1065G7 (4 cores / 8 threads), 15.6 GB RAM (~5 GB free with Chrome open), Intel Iris Plus (no NVIDIA, no CUDA), Windows 11 Enterprise 26200 (managed), C: ~160 GB free. Python 3.14.10 only (no 3.12, so no TensorFlow venv). Long Paths **off**. Same hardware model as the first laptop, so its numbers compare like for like.

**Still blocked (application control, verified):** unsigned executables → "Permission denied"/"Access is denied": Git Bash `sort`/`timeout`, venv `pip.exe`/`edgewatch.exe` launchers, llama.cpp b12262 `llama-server.exe` (NotSigned). `/codex:review` failed there on 2026-11-10 and again on 2026-11-11 ("environment policy blocked repository access/inspection"; it asks to be given the diffs, so it reads the repo itself), **but `/codex:adversarial-review` ran to completion on 2026-11-11** (working tree = the vision-benchmark design doc; verdict approve, no findings). Its prompt embeds the diff, so it is the Codex review that worked there; whether Codex's own shell commands could read the repo there is unverified. Use `python -m ...`; GGUF/llama.cpp VLMs need another machine. Do not try to bypass it.

**No longer a problem:** the old VC++ runtime. System32 has 14.50.35719 incl. `vcruntime140_threads.dll`. **PyTorch 2.15.0+cpu (cp314) imports and trains** (backward + AdamW OK; 71 GFLOP/s fp32 1024² matmul, 4 threads) in `edgewatch\.venv-torch` (git-ignored; a venv under the deep scratchpad path would exceed 260 chars). mediapipe 1.2.2 works with protobuf 7.36.2. Network is fine: Hugging Face ~5 MB/s with 6 ranges, PyPI 4–5 MB/s.

**Measured there 2026-11-10** (battery 78–86%, Balanced, CPU 40–70% busy with Chrome): Laya int8 2 threads 1.17–1.40 s per decision (`iro doctor`), laya-bench p50 1244 ms (deepface) / 1305 ms (FER); emotion bench deepface 11.5 fps, FER-Plus 22.4 fps — all matching the first laptop.

**2026-11-12:**
- `/codex:adversarial-review` was **blocked** on the 18,500-line benchmark diff: it was too big to embed, so Codex tried to read the repo and the policy stopped it.
- **The sustained clock, measured on AC:** multi-core work runs at full turbo for ~20 s, then drops to the 15 W limit. YOLOv8n 640 ORT at 4 threads went from 64–71 to ~132 ms per call; 1 thread barely changes (184 → 194 ms).
  - Back-to-back benchmark rows there are all "sustained", and a short standalone timing reads ~2× faster.
  - psutil's `cpu_freq()` doesn't show it; the `% Processor Performance` counter does.
- **The memory kill:** Claude Code killed the idle session's background training job (EfficientNet-Lite0, ~3.6 GB RSS) when RAM ran critically low, with Chrome holding 5.3 GB of 16.7. Close big apps before long jobs, and never restart a killed job without asking.

Hardware present (enumerated only, never opened): Surface Camera Front, Surface IR Camera Front, Realtek Microphone Array. **Ask before opening any of them** ([[user-work-rules]]).

**Why:** the first laptop's restrictions cost long detours; knowing which still hold saves them.
**How to apply:** before suggesting native binaries, PyTorch paths or a Codex review, check the new machine's own note. Benchmark on AC and note the load. Related: [[edgewatch-project]].
