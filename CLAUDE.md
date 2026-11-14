# edgewatch: notes for Claude Code

An eldercare fall-detection camera pipeline (YOLO, then a tracker and event rules, then a small VLM,
then a typed decision model, then an incident state machine and a live dashboard), plus a benchmark
harness. Read **HANDOFF.md** first: project state, branches, measured results, decisions already
made, next steps. The numbers are in `docs/LOCAL.md`.

- **Branch:**
  - `iro-vision-bench` is the newest, so start there. It is `iro-autonomy-handoff` plus two things:
    - **The vision benchmark:**
      - its design (`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`, approved
        2026-11-11) and plan;
      - the code (`python -m edgewatch bench vision --bench configs/bench_vision.yaml`, under
        `src/edgewatch/bench/vision*.py` and `src/edgewatch/emotion/`);
      - the results (`handoff/bench/vision-bench-2026-11-12/`) and the recommendation
        (`docs/VISION_BENCH.md`).
      - **The recommendation waits for the user's consensus** (its section 7). Ask before building on
        it, and don't run it on IRO's Pi until the user connects it.
    - **The second laptop's handoff:** `handoff/README.md` (read it first) and `prompt.txt`.
  - `iro-autonomy-handoff`: everything below plus the IRO robot's autonomy (`iro-autonomy/`, its
    own CLAUDE.md and tests) and the handoff from the first laptop.
  - `local-cpu-emotion-fer`: the emotion profile with MediaPipe faces and the FER-Plus
    model (`configs/emotion_fer.yaml`, `docs/EMOTION_FER.md`).
  - `local-cpu-emotion`: facial emotion recognition (`configs/emotion.yaml`,
    `docs/EMOTION.md`, `python -m edgewatch emotion ...`), built on `local-cpu-laya`.
  - `local-cpu-laya` holds the fall pipeline with Laya.
  - `local-cpu` is the CPU laptop profile without Laya.
  - `main` is the Pi 5 + Hailo design.
- **Run through `python -m edgewatch ...`.** Console-script `.exe` launchers were blocked on the
  machine this was written on. Profile: `--config configs/local.yaml`, which extends `pipeline.yaml`.
- **Tests:** `python -m pytest -q`. They need no hardware and no models; the real-Laya parity test
  runs only when `models/laya/en` is installed.
- **Setup check:** `python -m edgewatch --config configs/local.yaml doctor`
- **Run:** `python -m edgewatch --config configs/local.yaml run --hold` plays the demo video;
  `run --source 0` uses the webcam. The dashboard is at http://127.0.0.1:8765/.
- **Laya:** `python -m edgewatch --config configs/local.yaml laya install` converts the checkpoint
  to ONNX without PyTorch. `laya check --model laya-en-fp32` must print PASS.
- **Benchmarks:** `bench detector|vlm|openjev|replay --bench configs/bench_local.yaml`, on AC power,
  with the conditions written next to the numbers.
- **Not in git:** `data/` (`edgewatch demo-set`) and `runs/`. Exceptions, chosen by the user (keep
  the repo private: they hold third-party weights, some unlicensed, and footage of people):
  - `handoff/assets/` holds the demo video, the converted `ferplus_pd.onnx`, the face test video
    and the IRO architecture PDF (force-added);
  - since 2026-11-14, `models/` is in git on `iro-vision-bench` and `iro-companion`, through Git
    LFS (46 files, 3.26 GB). Install Git LFS before cloning, or run `git lfs pull` after. Older
    branches don't track it, so switching to one removes `models/` until you switch back.
- **Commits:** commit or push only when the user asks; new directions get a new branch. Python and
  YAML files use LF line endings.
- **Zero-shot Laya is unreliable on two questions.** Its `fell` and `person_present` answers are
  wrong on this footage. That is why `laya.fell_from_tracker` and `laya.from_vlm` exist; change
  them only with measurements.
- **Windows with an old VC++ runtime:** `winrt.py` preloads a newer `msvcp140.dll` for onnxruntime.
  Call `winrt.ensure_msvc_runtime()` before `import onnx` in any process that also loads
  onnxruntime.
