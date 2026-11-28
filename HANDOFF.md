# Handoff: edgewatch, state as of 2026-11-06

> **Newest (2026-11-27):** branch `iro-companion` is the newest, and IRO's agreed vision settings are adopted
> there:
> - the IRO profiles `configs/iro_fer.yaml` and `configs/iro_deepface.yaml`;
> - the person check and the live-camera cap;
> - a safer installer.
>
> Start from [handoff/README.md](handoff/README.md) and `prompt.txt`.
>
> **Newer (2026-11-12):** branch `iro-vision-bench` is the newest. It holds:
> - the IRO robot work (`iro-autonomy/`, from `iro-autonomy-handoff`);
> - everything from the two laptops that worked on it, neither of which is available any more;
> - a vision benchmark for IRO's Pi 5, built and run on the second laptop, with a recommendation
>   (`docs/VISION_BENCH.md`) that waits for the user's consensus.
>
> Start from [handoff/README.md](handoff/README.md). The kickstart prompt for a new session is in
> `prompt.txt`.

Written at the end of the Claude Code sessions that built this repo on a Surface Laptop 3, for whoever
continues on another machine (a new Claude Code session has no memory of those sessions). The
measured numbers are in [docs/LOCAL.md](docs/LOCAL.md). The Pi + Hailo design is in
[README.md](README.md) and the benchmark protocol in [docs/EXPERIMENT.md](docs/EXPERIMENT.md).

## What this is

The user's team builds an AI eldercare camera for fall detection. Their demo video
(`VisionLearning_Project.mp4`) shows a cloud pipeline:
- a rolling 20 s frame buffer;
- Jev, TypeSafe AI's decision model, judging how fast and how someone went down and whether they
  get back up;
- a second vision model for ambiguous movement;
- a voice check-in ("are you okay?") as the cheat for telling a fall from lying down on purpose.

Measured frame by frame from the video:
- The demo is staged, and the dashboard samples at about 4 fps.
- One 0.70 s fall got two estimates: 1.00 s ("gradual") and 0.75 s ("rapid").
- The scene text lagged 4 to 8 s behind the video.
- The voice escalation came about 30 s after the fall.
- The dashboard's own cost readout is about $2.30 per hour per camera.

edgewatch is an open, local re-implementation of that idea plus a benchmark harness:
- **Perception:** YOLO-nano, on a Hailo NPU on a Raspberry Pi 5 or on the CPU with ONNX.
- **Tracking:** a two-tier tracker feeding timed event rules.
- **Semantics:** small vision-language models (VLMs) for on-demand descriptions.
- **Decisions:** a typed decision model (OpenJev, Laya or d1) answering `noul` / `choice` / `score`
  questions.
- **Incidents:** a state machine (suspected, then confirmed or escalated, then resolved as
  recovered or a false alarm).
- **Output:** spoken check-ins and a live dashboard laid out like the demo's.

## Branches (all on origin)

| Branch | Tip | Contents |
|---|---|---|
| `main` | `35d2593` | The Pi 5 + Hailo design: Hailo YOLO HEFs, llama.cpp / ONNX / Hailo-10H VLMs, OpenJev over HTTP, d1-2B, the benchmark harness |
| `local-cpu` | `12d9c31` | Adds the CPU-only laptop profile (`configs/local.yaml`): YOLOv8n and LFM2.5-VL-450M in-process on ONNX Runtime, the live dashboard, the VLM-direct fallback with the tracker's fall rule, and fixes for late and stale decisions |
| `local-cpu-laya` | `78ba29f` | Adds [Laya](https://huggingface.co/convaiinnovations/laya) as the in-process decision model, converted to ONNX without PyTorch. **Fall work goes here.** |
| `local-cpu-emotion` | on top of `local-cpu-laya` | Adds facial emotion recognition on a live camera, streamed like the fall profile (`configs/emotion.yaml`, [docs/EMOTION.md](docs/EMOTION.md)). **Emotion work goes here.** |
| `local-cpu-emotion-fer` | on top of `local-cpu-emotion` | A second emotion flavour: MediaPipe BlazeFace + the user's FER-Plus model (vicksam/fer-model, converted to ONNX); `configs/emotion_fer.yaml`, [docs/EMOTION_FER.md](docs/EMOTION_FER.md). The ONNX file is not in git: rebuild it with `scripts/convert_fer_model.py` in a TensorFlow venv. |
| `iro-autonomy-handoff` | on top of `local-cpu-emotion-fer` | The IRO companion robot's autonomy (`iro-autonomy/`: body service, reflexes, arbiter, Laya decider, voice direction, ZeroClaw bridge, teleop), `emotion bench --states`, and the old laptop's handoff (`handoff/`: assets including the converted `ferplus_pd.onnx` and the demo video, benchmark reports, memory notes, Codex review). **IRO work goes here.** |
| `iro-vision-bench` | on top of `iro-autonomy-handoff` | An indicative vision benchmark: memory, latency and accuracy of the face detectors, emotion classifiers and person detector that could run on IRO's Pi 5. Design approved 2026-11-11 (`docs/superpowers/specs/`), plan in `docs/superpowers/plans/`, code in `src/edgewatch/bench/vision*.py`, `src/edgewatch/emotion/` and `scripts/`. Run on 2026-11-12 (`handoff/bench/vision-bench-2026-11-12/`), then on IRO's Pi on 2026-11-13; the user agreed the recommendation (`docs/VISION_BENCH.md`) on 2026-11-13 and 14. Also the second laptop's handoff: `handoff/README.md`, the user's requests, research notes and scripts, benchmark reports, rulings and memory notes. **Vision-benchmark work goes here.** |
| `iro-companion` | on top of `iro-vision-bench` | The user's branch for developing IRO as a companion (made 2026-11-13). Adds IRO's own software untouched (`iro-robot/`), and on 2026-11-27 the agreed vision settings: the IRO profiles `configs/iro_fer.yaml` and `configs/iro_deepface.yaml`, the person check in its own thread, the live-camera cap and a safer installer (commits `3e92563` and `45c5571`). Start from `handoff/README.md`. **IRO companion work goes here.** |

History is linear up to `iro-vision-bench`: `main` ← `local-cpu` ← `local-cpu-laya` ← `local-cpu-emotion` ← `local-cpu-emotion-fer` ← `iro-autonomy-handoff` ← `iro-vision-bench`. `iro-companion`
branches from `iro-vision-bench` and merges it in after each benchmark change. Nothing has been merged into `main`; the
user asked for each direction on its own branch.

## How the pipeline works

```
camera ─► YOLO (ort_detector / hailo_detector) ─► two-tier tracker ─► event rules (events.py)
   descent (timed from the full-rate track), low_posture, long_lie, rose_up, camera moved, motion alarm
        │ events, user questions, rechecks
        ▼  worker thread (pipeline.py): keyframes pinned from the 20 s buffer
VLM (vlm/lfm2vl.py in-process; llama.cpp; Hailo-10H) ─► evidence text (decision/evidence.py)
        ▼
decision model: Laya in-process (decision/laya.py) | OpenJev HTTP (decision/openjev.py) | VLM-direct
        ▼  + the tracker's fall rule (semantic.apply_motion)
incident state machine (decision/state.py) ─► dashboard / API (api.py, web/dashboard.html), logs, voice
```

| Path | What it holds |
|---|---|
| `src/edgewatch/pipeline.py` | Main loop, job queue, pre-emption, the two detector sessions, dashboard state |
| `src/edgewatch/semantic.py` | One analysis: VLM, then evidence, then decision. Holds the VLM-direct fallback and the Laya path |
| `src/edgewatch/events.py` | Event rules, including the motion alarm that cancels a running scene check when a head drops |
| `src/edgewatch/perception/` | `ort_detector.py` (CPU YOLO), `hailo_detector.py`, `cv_detector.py`, `tracker.py`, `nms.py` |
| `src/edgewatch/vlm/lfm2vl.py` | LFM2.5-VL on ONNX Runtime without PyTorch (NumPy image processor, chat template, cancellation via `RunOptions.terminate`) |
| `src/edgewatch/decision/laya_onnx.py` | Laya safetensors to one ONNX graph (NumPy + `onnx`), and the int8 recipe |
| `src/edgewatch/decision/laya.py` | Laya runtime: tokenizer, laya 0.3.4 prompt building and calibrated decoding, `LayaDecider` (OpenJev-client interface) |
| `src/edgewatch/decision/laya_setup.py` | `laya install` (download, convert, quantize) and `laya check` (Convai's reference rows) |
| `src/edgewatch/decision/evidence.py` | The state text: timestamped detector summary, speed in words, how the person went down earlier |
| `src/edgewatch/decision/state.py` | Incident manager, with rules for decisions that arrive late or describe an older moment |
| `src/edgewatch/bench/` | Detector, VLM, decision (`bench openjev`, which also runs in-process Laya) and end-to-end `replay` benchmarks; `report.py` |
| `src/edgewatch/models.py` | Downloads (resumable, parallel byte ranges for large files) and the model registries |
| `src/edgewatch/winrt.py` | Windows only: preloads a newer `msvcp140.dll` so onnxruntime loads on old VC++ runtimes; does nothing elsewhere |
| `src/edgewatch/demo_set.py` | Builds `data/demo` (49 labelled samples and three clips: fall, get-up, sit-down) from the demo video |
| `configs/local.yaml` | The CPU profile; extends `pipeline.yaml` (the Pi defaults) |
| `configs/questions.yaml` | The typed questions and the VLM prompts |
| `configs/models.yaml` | VLM and decider registries (`laya-en-int8`, `laya-en-fp32`, ...) |
| `configs/bench_local.yaml` | Benchmark settings for the CPU profile |

## Setting up on a new machine

**Since 2026-11-14, `models/` is in git** on `iro-vision-bench` and `iro-companion`, through Git LFS
(46 files, 3.26 GB): install Git LFS before cloning, and skip the `models download`, `laya install`
and `emotion install` lines below on those branches. Otherwise, the repo does not contain the models,
the data, the run logs or the demo video (`models/`, `data/`, `runs/`, `bin/`, `third_party/` and
`*.mp4` are git-ignored). Recreate them:

```powershell
git clone https://github.com/PrithiveenKumaarRamkumar/edgewatch.git
cd edgewatch
git checkout local-cpu-laya
python -m venv .venv                                       # Python 3.11+; built on 3.14.10
.\.venv\Scripts\python -m pip install -e ".[cv,dev,local]"   # Linux/macOS: .venv/bin/python -m pip ...
# copy VisionLearning_Project.mp4 to ~/Downloads/ (configs/local.yaml camera.demo_video) — not in git
.\.venv\Scripts\python -m edgewatch demo-set                                   # data/demo from the video
.\.venv\Scripts\python -m edgewatch models download-onnx yolov8n
.\.venv\Scripts\python -m edgewatch models download lfm25-vl-450m-ort-q4-vq8      # 0.7 GB
.\.venv\Scripts\python -m edgewatch --config configs/local.yaml laya install       # 0.85 GB, ~3-5 min
.\.venv\Scripts\python -m edgewatch --config configs/local.yaml laya check --model laya-en-fp32 --limit 3
.\.venv\Scripts\python -m edgewatch --config configs/emotion.yaml emotion install       # local-cpu-emotion: 7.4 MB
.\.venv\Scripts\python -m pytest            # no -q: pyproject.toml already sets it, and -qq hides the summary
.\.venv\Scripts\python -m edgewatch --config configs/local.yaml doctor
```

`laya install` downloads the English checkpoint, converts it to ONNX and quantizes it:
- **Download:** the safetensors checkpoint (0.85 GB).
- **fp32 graph:** `models/laya/en/model.onnx` plus its `.data` file, 1.58 GB.
- **int8 graph:** `model_int8.onnx`, 0.78 GB.
- **Clean-up:** it deletes the download afterwards unless you pass `--keep-source`. It needs about
  3.5 GB free while it runs.

`laya check --model laya-en-fp32` must print `PASS`. A `doctor` FAIL for llama-server only matters
if you want the GGUF VLMs.

To run:

```powershell
python -m edgewatch --config configs/local.yaml run --hold        # the demo video; http://127.0.0.1:8765/
python -m edgewatch --config configs/local.yaml run --source 0    # webcam (Ctrl+C to stop)
python -m edgewatch --config configs/local.yaml --set laya.enabled=false run --source 0   # without Laya
```

Benchmarks (plug in first): see the commands in [docs/LOCAL.md](docs/LOCAL.md#benchmark). The
end-to-end one is:

```powershell
python -m edgewatch --config configs/local.yaml bench replay --bench configs/bench_local.yaml --bench-set "replay.vlms=[lfm25-vl-450m-ort-q4-vq8]"
```

## What has been measured (details and conditions in docs/LOCAL.md)

All on a Surface Laptop 3: i7-1065G7 (4 cores, 8 threads, 15 W), 16 GB, no GPU, Windows 11.

- **Detector, YOLOv8n on ONNX Runtime:** 65 ms per frame with 4 spinning threads, 202 ms on 1
  thread. The pipeline uses four threads while the VLM is idle and one while it works.
- **VLM, LFM2.5-VL-450M** (q4 decoder, q8 vision encoder; the default):
  - Speed: 2.75 s to the first token, and a 4.8 s narration of 3 frames.
  - Accuracy: posture 8/8, person present 8/8, on the floor 6/8.
  - It cannot tell whether someone fell: its answer follows the prompt wording, not the video.
  - It reads three frames as three people, so scene checks send only the latest frame.
  - A compact prompt was rejected: 13/32 answers right against 23/32.
- **The tracker's fall rule.** The person is down now, and either their head dropped at 0.85
  standing heights per second or faster, or they dropped out of the detector's view part-way down.
  It got 12 of 12 logged descents right, but it is calibrated on one person in one room.
- **Laya:**
  - The converted fp32 graph gives official laya 0.3.4's answers on 44 of 44 of Convai's reference
    rows (largest probability difference 7e-6).
  - Dynamic int8 on every MatMul kept only 37/44 top answers. Keeping each layer's MLP output
    projection and the decision head in fp32 kept 43/44 and runs about 2.3 times faster than fp32.
  - Zero-shot, Laya gets posture, the kind of descent and mostly on-the-floor right.
  - Its `fell` does not separate falls from sit-downs, and its `person_present` stays near "no"
    (issue #156 in its model card).
  - Its answers are sensitive to irrelevant wording: renaming the VLM inside the evidence text
    moved them by up to 0.29.
  - So `fell` and `descent` come from the tracker (`laya.fell_from_tracker`), and `person_present`
    comes from the VLM (`laya.from_vlm`).
- **End to end on the labelled clips:**
  - With VLM-direct on AC power, the fall is confirmed 7.6 s after the person reaches the floor.
  - With Laya, the outcomes are the same: the fall is confirmed, the get-up raises nothing and the
    sit-down is closed as a false alarm.
  - Laya's latency was only measured on a throttled laptop (16% charge): +19.3 s to confirm, and
    about 6.5 s per 5-question Laya decision. **Laya at full speed has not been measured.**
- **Tests:** 64 pass. `tests/test_laya.py` checks the converter against an independent NumPy
  forward pass on a tiny random model. A real-checkpoint test runs when `models/laya/en` is installed.

## The emotion profile (`local-cpu-emotion`)

The user asked for the method of a cloned project, `facial_reaction`, streamed like the fall pipeline.
That project is manish-9245's 47-line script: Haar faces, then `DeepFace.analyze(face,
actions=['emotion'])` per frame, shown in an OpenCV window.

- **Code:** `src/edgewatch/emotion/` (faces, classifier, tracking, pipeline, check), the dashboard
  `web/emotion.html`, the settings `configs/emotion.yaml` and the command `python -m edgewatch emotion
  install|run|check`.
- **The model:** deepface's emotion model, as the ONNX graph deepface publishes, fed exactly as
  `DeepFace.analyze` feeds it. No TensorFlow (none for Python 3.14 here), and no second OpenCV package.
- **Checked against deepface 0.0.104**, installed in `.venv-deepface`, which is git-ignored. Given the
  same crops it is identical to 1e-7. Through each one's own detection and alignment, the top emotion
  agrees on 20 of 24 faces with YuNet and 19 of 24 with Haar; the crop decides borderline faces.
- **Speed:** on a 1280×720, 15 fps video the loop keeps up: YuNet 30 ms and the emotion model 6 ms per
  frame, with 1 frame in 435 dropped.
- **Not yet run on the user's webcam:** it would switch on their camera, so that was left to them.
- **Haar needs OpenCV's contrib build:** OpenCV 5 keeps `CascadeClassifier` only there. YuNet, the
  default, works with the plain build.
- **Possible next steps:**
  - the webcam test;
  - tuning `checkin_after_s` and `hold_s` on real footage;
  - sending emotion events to Laya for a typed "distressed?" decision, as the fall profile does;
  - a stronger emotion model if FER-2013's limits show on real faces.

## Decisions already made, with the reasons

- **Evidence statements carry their time.** In the demo, stale text stayed on screen ("no visible
  fall" while the person was on the floor).
- **Descents are timed from the full-rate track.** The demo's 4 fps gave two different durations
  for one fall.
- **Two detector sessions plus the motion alarm.** The fall must be timed at full frame rate even
  while the VLM runs. The alarm cancels a running scene check (`RunOptions.terminate`), and new
  scene checks then wait 3 s.
- **Rules for late decisions.** A late decision closes only its own incident, and a newer descent
  splits into an incident of its own. A decision about a moment before the incident began is only
  recorded. Rechecks whose incident has closed are dropped. With nothing open, a decision about a
  moment before the person last got back up opens nothing. All of these come from bugs seen in
  slow live runs.
- **Prompt wording for the 450M VLM.** The prompt says the frames come from one camera, show the
  same person, and asks about the latest frame. The description field is listed last, and the
  scene line falls back to a sentence built from the answers when the model leaves it out.
- **Laya's inputs.** The VLM is asked only person, posture and on-the-floor
  (`semantic.evidence: direct`). The descent speed is put into words against this camera's
  calibration (`speed_words`). Scene checks only refresh the description (`periodic_decisions:
  false`).
- **The int8 recipe.** Per-tensor dynamic activation quantization flattens the heavy-tailed input
  of ModernBERT's MLP output projection, so those MatMuls and the decision head stay fp32
  (`FLOAT_MATMULS` in `laya_onnx.py`).

## The old laptop's restrictions: check which apply to the new machine

- **Application control** blocked unsigned `.exe` files there: llama.cpp's binaries, pip
  console-script launchers such as `edgewatch.exe`, even Git Bash's `sort.exe` and `timeout.exe`.
  Always use `python -m edgewatch`. Because of this, the GGUF VLMs (SmolVLM, Moondream 2, Qwen-VL,
  InternVL3) were never measured.
- **An old Visual C++ runtime (14.24).** PyTorch cannot load there, so OpenJev, the official `laya`
  package and Laya fine-tuning were impossible. onnxruntime needs the `msvcp140.dll` preload, which
  `winrt.py` does automatically. In a process that also uses onnxruntime, preload it before
  `import onnx`.
- **Power.** On battery, and even on AC at low charge, the laptop ran about twice as slow, and
  closing the lid suspended a benchmark. Benchmark on AC with a healthy charge.
- **Network.** Hugging Face gave 0.3 MB/s per connection, so large downloads use 6 parallel ranges
  (`EDGEWATCH_DOWNLOAD_CONNECTIONS`).

On a machine with a current VC++ runtime, or on Linux or macOS, PyTorch probably works. That
re-opens OpenJev (`python -m edgewatch openjev install --backend verdict|laya`), the official
`laya` package and `laya-serve`, fine-tuning Laya, and the llama.cpp VLMs.

## Suggested next steps, most useful first

1. **Measure Laya at full speed.** Run the replay command above on AC, then the same with
   `--set laya.enabled=false` for the VLM-direct baseline, and put the numbers in `docs/LOCAL.md`.
2. **Test on the user's webcam** and calibrate `semantic.direct_motion.fast_peak_hps` for their
   camera placement. Simulate falls only onto a mattress or cushions.
3. **Fine-tune Laya on this camera's own decisions** if PyTorch works there. Laya's authors call
   that the step that brings its accuracy (their notebook:
   `github.com/NandhaKishorM/laya/notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb`). The
   converter works on any Laya checkpoint folder (`rl_agent_config.json`, `encoder/config.json`,
   `tokenizer/`, `model.safetensors`). Re-run `scripts/laya_probe.py`, which reproduces the
   zero-shot table in `docs/LOCAL.md`, then re-test letting Laya decide `fell`
   (`laya.fell_from_tracker: false`).
4. **Try the other Laya checkpoints.** `laya-multilingual-int8` (mmBERT-base, about a third of the
   compute; compare with `onnx-community/laya-multilingual-ONNX`, since no reference rows exist)
   and `laya-typed-decisions-int8`.
5. **Benchmark the GGUF VLMs** where llama.cpp can run: `bench vlm --bench configs/bench_local.yaml`.
6. **Deploy `main` on a Raspberry Pi 5 with Hailo.** Which HAT the user owns is unknown: ask.
7. **Decide whether to merge** `local-cpu-laya` (and `local-cpu`) into `main`.

## How the user wants to work

- Commit or push only when asked. Each new direction gets its own branch.
- Measure before claiming, and record the conditions with the numbers (power state, threads, model
  variant).
- Never work around application control or other security policies. Stop only processes you
  started.
- Keep `docs/LOCAL.md` in step with what was measured. Python and YAML files use LF line endings
  (`.gitattributes`).
