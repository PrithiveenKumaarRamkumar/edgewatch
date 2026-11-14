---
name: second-laptop
description: "The second laptop (used 2026-11-10 to 14) — Surface Laptop 3 like the first laptop; application control still blocks unsigned .exe (llama.cpp, launchers); /codex:review always blocked; /codex:adversarial-review ran only on a small doc diff (2026-11-11), blocked on code 2026-11-12 and 2026-11-13; VC++ 14.50 present, PyTorch 2.15 CPU works; Git LFS 3.8.1 works; 4-thread speed halves after ~20 s (15 W limit); close Chrome before long jobs (memory kill)"
metadata:
  type: project
---

**This note describes the second laptop, not the machine reading it.** Survey the new machine yourself (prompt.txt, step 3) and write its own note; keep this one for comparing numbers.

Surveyed 2026-11-10. Microsoft Surface Laptop 3, i7-1065G7 (4 cores / 8 threads), 15.6 GB RAM (~5 GB free with Chrome open), Intel Iris Plus (no NVIDIA, no CUDA), Windows 11 Enterprise 26200 (managed), C: ~160 GB free. Python 3.14.10 only (no 3.12, so no TensorFlow venv). Long Paths **off**. Same hardware model as the first laptop, so its numbers compare like for like.

**Still blocked (application control, verified):** unsigned executables → "Permission denied"/"Access is denied": Git Bash `sort`/`timeout`, venv `pip.exe`/`edgewatch.exe` launchers, llama.cpp b12262 `llama-server.exe` (NotSigned). `/codex:review` failed here on 2026-11-10 and again on 2026-11-11 ("environment policy blocked repository access/inspection"; it asks to be given the diffs, so it reads the repo itself), `/codex:adversarial-review` ran to completion only on 2026-11-11, when the working tree was one design doc small enough to embed in its prompt (verdict approve). On code it was blocked too: 2026-11-12 (diff too big to embed) and 2026-11-13 (25-file working tree: "execution policy rejected read-only git commands", verdict "needs-attention" meaning not reviewed). So neither Codex command can review code here; use a fresh Claude reviewer subagent with a diff file instead, and record the blocked attempt in `handoff/codex-review.md`. Use `python -m ...`; GGUF/llama.cpp VLMs need another machine. Do not try to bypass it.

**No longer a problem:** the old VC++ runtime. System32 has 14.50.35719 incl. `vcruntime140_threads.dll`. **PyTorch 2.15.0+cpu (cp314) imports and trains** (backward + AdamW OK; 71 GFLOP/s fp32 1024² matmul, 4 threads) in `edgewatch\.venv-torch` (git-ignored; a venv under the deep scratchpad path would exceed 260 chars). mediapipe 1.2.2 works with protobuf 7.36.2. Network is fine: Hugging Face ~5 MB/s with 6 ranges, PyPI 4–5 MB/s. **Git LFS 3.8.1** (bundled with Git for Windows) runs. Uploading `models/` (3.26 GB, 46 objects) to GitHub on 2026-11-14 took 71 min (17:31–18:43) on the public `xfinitywifi` network, about 0.76 MB/s. Run big pushes in the background, with `GIT_LFS_PROGRESS=<file>` to watch them.

**Measured here 2026-11-10** (battery 78–86%, Balanced, CPU 40–70% busy with Chrome): Laya int8 2 threads 1.17–1.40 s per decision (`iro doctor`), laya-bench p50 1244 ms (deepface) / 1305 ms (FER); emotion bench deepface 11.5 fps, FER-Plus 22.4 fps — all matching the first laptop.

**Sustained clock (measured 2026-11-12, on AC):** multi-core work runs at full turbo for ~20 s, then drops to the 15 W limit. YOLOv8n 640 ORT at 4 threads went from 64–71 ms per call to ~132 ms; 1 thread barely changes (184 → 194 ms). So back-to-back benchmark rows here are all "sustained", thread scaling looks poor (1→4 threads: 194 → 141 ms), and a short standalone timing reads ~2× faster than the benchmark. Windows' psutil `cpu_freq()` does not show this; the `\Processor Information(_Total)\% Processor Performance` counter (typeperf) does.

**Memory kill (2026-11-12):** Claude Code kills an *idle* session's background shell when RAM runs critically low. EfficientNet-Lite0 training (batch 128, 112 px) needs ~3.6 GB RSS. With Chrome holding 5.3 GB of the 16.7 GB it was killed a minute in; with Chrome closed (2.3 GB) it finished with ≥4 GB free. Ask the user to close Chrome before long jobs, and never restart a killed job without asking (the notice says so).

Hardware present (enumerated only, never opened): Surface Camera Front, Surface IR Camera Front, Realtek Microphone Array. **Ask before opening any of them** ([[user-work-rules]]).

**Why:** the first laptop's restrictions cost long detours; knowing which still hold saves them.
**How to apply:** before suggesting native binaries, PyTorch paths or a Codex review, check here. Benchmark on AC and note the load. Related: [[edgewatch-project]].
