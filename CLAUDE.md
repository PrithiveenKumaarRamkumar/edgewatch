# edgewatch: notes for Claude Code

An eldercare fall-detection camera pipeline (YOLO, then a tracker and event rules, then a small VLM,
then a typed decision model, then an incident state machine and a live dashboard), plus a benchmark
harness. Read **HANDOFF.md** first: project state, branches, measured results, decisions already
made, next steps. The numbers are in `docs/LOCAL.md`.

- **Branch:**
  - `local-cpu-emotion-fer` is the newest: the emotion profile with MediaPipe faces and the FER-Plus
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
- **Not in git:** `models/`, `data/` (`edgewatch demo-set`), `runs/`, and the demo video
  (`~/Downloads/VisionLearning_Project.mp4`).
- **Commits:** commit or push only when the user asks; new directions get a new branch. Python and
  YAML files use LF line endings.
- **Zero-shot Laya is unreliable on two questions.** Its `fell` and `person_present` answers are
  wrong on this footage. That is why `laya.fell_from_tracker` and `laya.from_vlm` exist; change
  them only with measurements.
- **Windows with an old VC++ runtime:** `winrt.py` preloads a newer `msvcp140.dll` for onnxruntime.
  Call `winrt.ensure_msvc_runtime()` before `import onnx` in any process that also loads
  onnxruntime.
