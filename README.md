# edgewatch

> Picking this up on a new machine or in a new Claude Code session? Start with
> [HANDOFF.md](HANDOFF.md); `prompt.txt` is a ready-made first message for Claude Code.

Real-time person perception on a Raspberry Pi 5 with a Hailo NPU, on-demand semantic
understanding with small vision-language models, and typed decisions with
[OpenJev](https://github.com/razorback16/openjev), plus a benchmark harness that measures every layer.

```
camera (Picamera2 / USB / RTSP / file)
   │ 30 fps
   ▼
YOLO-nano on the Hailo NPU (yolov8n / yolov11n / yolov6n HEF)      CPU fallback: same weights, OpenCV DNN
   ▼
two-tier tracker ─► event rules: descent (timed), low posture, long lie, rose up, camera moved
   │                     │ on event / user query / recheck
   ▼                     ▼
rolling buffer ──keyframes──► VLM: llama.cpp (CPU) | ONNX Runtime (LFM2.5-VL) | Hailo-10H (Qwen2-VL)
(20 s at 10 fps)                  ▼ description
                          evidence text: kinematics + description, every statement timestamped
                                  ▼
                          OpenJev /v1/systemone (Verdict or Laya on the CPU, DiffusionGemma on a GPU)
                          or d1-2B on the same wire API (text + images, CPU)
                                  ▼ noul / choice / score answers with probabilities
                          incident state machine ─► logs, webhook, local voice command
```

Perception never waits for semantics: the VLM and OpenJev run on a worker thread, triggered by
events, user questions or rechecks, while the detector keeps running at camera rate.

## Local CPU mode (branch `local-cpu`)

To try everything on an ordinary laptop (no Pi, no Hailo, no GPU) with a live dashboard laid out like
the original demo:

```powershell
pip install -e ".[cv,dev,local]"
python -m edgewatch models download-onnx yolov8n
python -m edgewatch models download lfm25-vl-450m-ort-q4-vq8     # 0.7 GB
python -m edgewatch --config configs/local.yaml laya install      # Laya, converted to ONNX locally
python -m edgewatch --config configs/local.yaml run --hold        # http://127.0.0.1:8765/
```

YOLOv8n, LFM2.5-VL-450M (or 1.6B) and the [Laya](https://huggingface.co/convaiinnovations/laya)
decision model run in-process on ONNX Runtime, with no llama.cpp binary and no PyTorch:
- **Laya without PyTorch.** edgewatch converts Laya's safetensors weights to ONNX itself.
  `laya check` confirms the fp32 graph gives official Laya's answers on Convai's reference rows.
- **The tracker decides "fell".** Zero-shot, Laya reads posture and the floor well but does not
  separate falls from sit-downs, so the tracker's descent speed decides that.
- **Without Laya**, the VLM answers the questions itself, labelled VLM-direct on the dashboard.

Measured on a 4-core laptop, VLM-direct confirms a fall about 8 s after the person reaches the
floor, and Laya adds its decision pass. See [docs/LOCAL.md](docs/LOCAL.md) for the benchmark
results.

## Facial emotion mode (branch `local-cpu-emotion`)

The same streamed dashboard, with facial emotion recognition instead of fall detection:
- **Faces:** OpenCV finds them: YuNet by default, or the Haar cascade like the
  [facial_reaction](https://github.com/manish-9245/Facial-Emotion-Recognition-using-OpenCV-and-Deepface)
  project.
- **Emotions:** [deepface](https://github.com/serengil/deepface)'s emotion model reads each face,
  in-process on ONNX Runtime with no TensorFlow. Given the same face crop it agrees with the deepface
  package to 1e-7.
- **Over time:** each face's emotions are smoothed, emotion changes become events, and a lasting
  negative emotion prompts a spoken check-in.

```powershell
python -m edgewatch --config configs/emotion.yaml emotion install            # 7.4 MB
python -m edgewatch --config configs/emotion.yaml emotion run --source 0     # webcam -> http://127.0.0.1:8765/
```

Add `--structure mediapipe|mtcnn|haar` to show a facial landmark / mesh view with head pose and movement
next to the stream. See [docs/EMOTION.md](docs/EMOTION.md).

A second flavour (branch `local-cpu-emotion-fer`, `configs/emotion_fer.yaml`) pairs MediaPipe's
BlazeFace face detector (about 3× cheaper than YuNet here) with a custom FER-Plus model
(vicksam/fer-model, 8 emotions including contempt, converted to ONNX). See
[docs/EMOTION_FER.md](docs/EMOTION_FER.md).

## Design notes from the VisionLearning demo

The original demo (a cloud pipeline over a 20 s window sampled at 4 fps) was measured frame by
frame before this project was designed. Each problem found there has a counterpart here:

| Seen in the demo | What edgewatch does |
|---|---|
| 4 fps sampling: two estimates of one 0.70 s fall (1.00 s "gradual" vs 0.75 s "rapid") | YOLO runs at camera rate on the NPU and descents are timed from the full-rate track. On the demo footage edgewatch measures **0.67 s** (truth 0.70 s) and the sit-down 1.23 s (truth ~1.3 s) |
| Scene text 4-8 s stale, shown as current ("no visible fall" while the person was on the floor) | every statement in the evidence carries its time relative to the event |
| After 36 s: "no witnessed lowering in this window" | incidents are latched in a state machine, independent of the rolling buffer |
| Two people merged into one narrative | tracks have ids, and the evidence names the track |
| Camera moved twice, unnoticed | phase-correlation camera-motion check (it found the demo camera still settling) |
| Cloud model calls, about $2.30/hour per camera by the demo's own cost readout | everything runs locally; the benchmark measures RAM, latency and temperature instead |
| (Found while building this) YOLOv8n scored the curled-up person 0.07-0.20 | two-tier tracking, dormant tracks for people lost while low, "lost during descent" events |

## What runs where

| Component | Pi 5 + AI HAT+ / AI Kit (Hailo-8, 8L) | Pi 5 + AI HAT+ 2 (Hailo-10H) | Dev machine |
|---|---|---|---|
| YOLO-nano detector | NPU, HEF from Model Zoo v2.20.0 | NPU, HEF from Model Zoo v5.5.0 | CPU, ONNX (same YOLOv8n weights) |
| VLMs (llama.cpp GGUF) | CPU | CPU | CPU |
| LFM2.5-VL (ONNX Runtime) | CPU, `.venv-liquid` | CPU | CPU |
| Qwen2-VL-2B | - | NPU (shared with the detector) | - |
| OpenJev | Verdict (151M) or Laya (421M) on the CPU, `.venv-openjev` | same | same, or DiffusionGemma on a 24 GB+ NVIDIA GPU (accepts images) |
| d1-2B decider | CPU, ONNX (`.venv-liquid`) | same | same |

## Models

| Registry name | Family | Params | Quantization | Runtime | Files |
|---|---|---|---|---|---|
| `smolvlm-256m` | SmolVLM | 256M | Q8_0 (no Q4 published: quality collapses) | llama.cpp | 279 MB |
| `smolvlm-500m` | SmolVLM | 500M | Q8_0 | llama.cpp | 546 MB |
| `lfm25-vl-1.6b-q4` / `-q8` | LFM2.5-VL | 1.6B | Q4_0 / Q8_0, same Q8_0 projector | llama.cpp | 1.28 / 1.83 GB |
| `lfm25-vl-1.6b-onnx-q4` / `-q8` | LFM2.5-VL | 1.6B | ONNX q4 / q8, same int8 vision encoder | onnxruntime-genai ([Liquid4All/onnx-export](https://github.com/Liquid4All/onnx-export)) | exported locally |
| `moondream2-f16` / `-q8` / `-q4` | Moondream 2 (2025-04-14) | 1.9B | F16 published; Q8_0 / Q4_K_M quantized locally | llama.cpp | 3.75 GB (F16) |
| `qwen3-vl-2b-q4` / `-q8` | Qwen3-VL | 2B | Q4_K_M / Q8_0 | llama.cpp | 1.55 / 2.28 GB |
| `qwen2-vl-2b-hailo` | Qwen2-VL | 2B | Hailo-compiled | Hailo-10H NPU | HEF via hailo-apps |
| `d1-2b-q4` / `-q8` (decider) | d1 (LFM3-VL-2B) | 2B | ONNX q4 / q8 | onnxruntime (`.venv-liquid`) | ~1.9 / 2.3 GB |

`python -m edgewatch models list` shows what is downloaded. GGUF names and sizes were checked
against the Hugging Face repos on 2026-11-05; HEF links come from the Hailo Model Zoo docs.

## Quick start: Raspberry Pi 5

```bash
git clone <this repo> edgewatch && cd edgewatch
scripts/setup_pi.sh                                   # apt (hailo-all or hailo-h10-all), venv, llama.cpp, models, OpenJev
.venv/bin/python -m edgewatch openjev run &           # OpenJev Verdict on 127.0.0.1:8080
.venv/bin/python -m edgewatch run                     # live pipeline + local API on 127.0.0.1:8765

curl -s localhost:8765/status
curl -s -X POST localhost:8765/ask -d '{"question": "What is the person doing?"}'
curl -s -X POST localhost:8765/decide -d '{}'         # VLM + OpenJev typed answers for the last 3 s
curl -s localhost:8765/frame.jpg -o now.jpg
```

Use the official 27 W power supply and an active cooler: VLM inference keeps all four cores busy,
and the benchmark records throttling (`vcgencmd get_throttled`) so throttled runs are visible.

## Quick start: development machine (no Hailo)

```powershell
scripts\setup_dev.ps1                                 # Windows; on Linux: pip install -e ".[cv,dev]"
python -m edgewatch demo-set                          # labelled samples + clips from VisionLearning_Project.mp4
python -m edgewatch --set camera.realtime_files=false run --source data/demo/clips/fall.mp4 --no-semantic
python -m edgewatch doctor
```

`python -m edgewatch` always works. The `edgewatch` console script may be blocked on managed
Windows machines (see Known limitations).

## Decision layer

The questions live in [configs/questions.yaml](configs/questions.yaml) in the Jev wire format
(`noul`, `choice`, `score`) and go unchanged to OpenJev, hosted Jev, or d1:

```bash
python -m edgewatch openjev install --backend verdict    # or laya; pinned OpenJev commit, CPU PyTorch
python -m edgewatch openjev run --backend verdict --port 8080
python -m edgewatch liquid install                       # Liquid4All/onnx-export, pinned (Python 3.12+)
python -m edgewatch models download d1-2b-q4
python -m edgewatch liquid serve-d1 --decider d1-2b-q4 --port 8182   # d1 behind /v1/systemone
```

To use a GPU box running OpenJev's DiffusionGemma image (which reads images directly), set
`openjev.base_url` to it and `openjev.send_images: true`. For detector-only decisions (no VLM at all),
set `semantic.vlm: none`.

## Benchmarks

```bash
python -m edgewatch bench detector                       # Hailo HEFs vs CPU on identical frames
python -m edgewatch bench vlm                            # every VLM in configs/bench.yaml
python -m edgewatch bench openjev --vlm-run runs/<...>-vlm   # same evidence to every decision endpoint
python -m edgewatch bench replay                         # labelled clips through the whole pipeline
python -m edgewatch report runs/<...>                    # report.md + CSVs
```

The protocol (research questions, metrics, how to record and label your own footage, threats to
validity) is in [docs/EXPERIMENT.md](docs/EXPERIMENT.md).

## Status

Verified on the development laptop (Surface Laptop 3, i7-1065G7, Windows 11, no Hailo), 2026-11-05:

- 33 tests pass on `main` (64 on `local-cpu-laya`). They include a whole-pipeline run on the demo's fall clip, and fake OpenJev and
  llama-server endpoints built from OpenJev's source (`openjev/api.py`, `engine.py`) and llama-server's
  response format.
- Perception on the demo clips, CPU YOLOv8n, against frame-by-frame ground truth:

  | Clip | edgewatch | Ground truth |
  |---|---|---|
  | fall | descent at 11.60 s, 0.67 s long, 68% drop | on the floor at 11.60 s, 0.70 s, 66% |
  | sit-down | descent at 9.57 s, 1.23 s long | seated at ~9.7 s, ~1.3 s |

- CPU detector: 10.1 FPS, inference p50 71 ms (p95 134 ms).

Not yet run on real hardware or real servers: the Hailo detector and Hailo-10H VLM (no HAT here),
the llama.cpp VLMs (blocked by that laptop's application control), and OpenJev's CPU backends and
the Liquid ONNX tools (PyTorch needs a newer Visual C++ runtime there). On the Pi, start with
`python -m edgewatch doctor`, then `bench detector`, `bench vlm --models smolvlm-256m --limit 5`.

## Layout

```
configs/        pipeline.yaml (live), models.yaml (registry), questions.yaml (OpenJev), bench.yaml (matrix)
src/edgewatch/  camera, buffer, perception/ (Hailo, OpenCV, tracker), events, vlm/ (llama.cpp, Liquid ONNX
                server, Hailo-10H), decision/ (OpenJev client, evidence, incident state), semantic, pipeline,
                api, bench/ (detector, vlm, openjev, replay, metrics, report), models, installers, doctor, cli
scripts/        setup_pi.sh, build_llamacpp.sh, setup_dev.ps1
tests/          unit tests with fake OpenJev and llama-server endpoints (no hardware needed)
data/ models/ runs/ bin/ third_party/    local only, git-ignored
```

## Known limitations

- COCO detectors are weak on people lying curled up. The two-tier tracker and the
  lost-during-descent rule keep the fall from being missed on the demo footage, but a pose model or
  fall-specific training would be more robust.
- A person who is already on the floor when tracking starts is picked up only once detected
  confidently. Set `events.periodic_s` to run scene checks regardless.
- OpenJev's Verdict reads at most 512 tokens and silently cuts the rest, so the evidence is capped
  at 1,200 characters; Laya reads 1,024.
- A HEF must match the installed HailoRT version. Lowering the on-chip NMS threshold at runtime
  depends on the HailoRT version; `bench detector` reports whether it took effect.
- Loading a d1 folder runs the checkpoint's own Python host code (like `trust_remote_code`).
- The demo set is one actor's staged fall in one room: a smoke test, not an evaluation.
- On the managed Windows laptop this was written on, application control refused unsigned
  executables ("Access is denied"): llama.cpp's binaries, pip's `edgewatch.exe` launcher, even Git's
  `sort.exe`. Its Visual C++ runtime (14.24, without `msvcp140_atomic_wait.dll` and
  `vcruntime140_threads.dll`) also cannot load current PyTorch, so OpenJev's Verdict/Laya and the
  Liquid tools could not start there. `edgewatch doctor` detects both conditions.

## Licenses

edgewatch has no license yet; choose one before sharing. Third-party models keep their own licenses,
as published: OpenJev, Verdict, Laya, SmolVLM, Qwen2-VL, Qwen3-VL and Moondream 2 are Apache-2.0;
LFM2.5-VL and d1 use the LFM Open License v1.0; Ultralytics YOLOv8/YOLO11 and YOLOv10 are AGPL-3.0
and YOLOv6 is GPL-3.0, which matters for a commercial product. Check each before shipping.
