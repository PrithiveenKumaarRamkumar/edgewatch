# edgewatch: notes for Claude Code

An eldercare fall-detection camera pipeline (YOLO, then a tracker and event rules, then a small VLM,
then a typed decision model, then an incident state machine and a live dashboard), plus a benchmark
harness. Read **handoff/README.md** first (the newest state, known issues and next steps), then
**HANDOFF.md** (edgewatch itself: project state, branches, measured results, decisions already
made). The numbers are in `docs/LOCAL.md`.

- **Branch:**
  - `iro-companion` is the newest, so start there. The user made it on 2026-11-13 for developing IRO as a
    companion. It is `iro-vision-bench` plus IRO's own software. `iro-robot/` holds untouched copies of the
    robot's programs:
    - `~/pi`, kept twice: as `pi_prithiveen/`, the development copy, and since 2026-11-29 as `pi/`, an
      untouched backup;
    - `~/pi2`, Jay's version.
    - **Read `iro-robot/README.md` before touching IRO.** Develop only in `~/pi_prithiveen` on the robot; leave
      `~/pi`, `~/pi2`, `~/robot-venv`, the firmware and the services alone. Since 2026-11-29 git may be set up on
      IRO, fed from the laptop, but commit and push only from the laptop's checkout. Ask before flashing the ESP32
      boards, and before opening IRO's mics.
    - **The third laptop's handoff (2026-11-27)** updated `handoff/README.md` and `prompt.txt` on this branch only.
    - **IRO's bring-up (2026-11-29)** has three documents:
      - the design, `docs/superpowers/specs/2026-11-29-iro-bringup-design.md`;
      - the runbook, `handoff/iro-bringup-runbook.md`;
      - the decisions, `handoff/iro-bringup-rulings.md`.

      Stop and tell the user before edgewatch runs on IRO's camera, and keep runs short until IRO has a cooler.
      It ran on IRO on 2026-11-30, and the demo and step D passed twice (`handoff/bench/iro-bringup-2026-11-30/`).
    - **IRO's camera is on its head, which rests tucked inside the shell:** lift the head before a camera-only run
      (`iro-robot/README.md`). The camera gives 640x480 only as MJPG, which the IRO profiles ask for.
  - `iro-vision-bench` is `iro-autonomy-handoff` plus two things:
    - **The vision benchmark:**
      - its design (`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`, approved
        2026-11-11) and plan;
      - the code (`python -m edgewatch bench vision --bench configs/bench_vision.yaml`, under
        `src/edgewatch/bench/vision*.py` and `src/edgewatch/emotion/`);
      - the results (`handoff/bench/vision-bench-2026-11-12/`) and the recommendation
        (`docs/VISION_BENCH.md`).
      - **The user agreed the recommendation, except its emotion model** (its section 7: 1a, 2a, 3b), after
        the benchmark ran on IRO itself, throttled with no fan (section 2, "On IRO's Pi 5";
        `handoff/bench/vision-bench-2026-11-12/pi-2026-11-13/`). What they agreed:
        - YuNet 0.7, with RetinaFace 0.7 as the fallback and MediaPipe dropped;
        - `opencv_threads=1`, `min_face_px=34`, the person check in its own thread, `camera.fps=15`;
        - both emotion models kept, switchable as today: FER-Plus by default, deepface with
          `IRO_EMOTION=deepface`. Their typed answer on 2026-11-13 was 3a, which retired deepface; on
          2026-11-14 they confirmed 3b instead.
        Section 6 lists what `iro-companion` was to adopt. It was adopted on 2026-11-27, in two new IRO
        profiles rather than the laptop profiles (the user's 2a):
        - the commits: `3e92563` (the code) and `45c5571` (the measurements);
        - the design and the plan: `docs/superpowers/`, dated 2026-11-27;
        - IRO's settings: `configs/iro_fer.yaml` and `configs/iro_deepface.yaml`;
        - every decision Claude took: `handoff/iro-companion-rulings.md`.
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
- **Tests:** `python -m pytest` (no `-q`: `pyproject.toml` already sets it, and a second one hides the summary line). They need no hardware and no models; the real-Laya parity test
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
