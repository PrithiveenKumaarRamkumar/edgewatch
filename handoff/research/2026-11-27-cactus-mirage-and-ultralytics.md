# Cactus Mirage and Ultralytics for IRO: two scans (2026-11-27)

The user asked whether these two projects could fit IRO's companion work
([`../requests/2026-11-27-third-machine.md`](../requests/2026-11-27-third-machine.md), item 3).

- **How the scans were done:** two read-only research agents read the user's local clones. They ran nothing from
  either repo.
  - cactus-compute/cactus: commit bb6ee02, 2026-11-22.
  - ultralytics/ultralytics: version 8.4.220, commit 20da7d2f5, 2026-11-27.
- **What Claude spot-checked against the source:**
  - Cactus's telemetry switch and who calls `track()`;
  - Ultralytics' Raspberry Pi 5 table;
  - YOLO26n's published COCO figures.
- **What is still open:** nothing here was measured. Every speed figure is a claim from the projects' own docs,
  under their conditions, except the estimates marked as the scan's own. Nothing has been adopted.

## Cactus Mirage: fits with conditions, as an optional scene-facts worker

**What it is.** A thin Python wrapper (`cactus/agent/mirage.py`) around Cactus's closed native engine and a 2-bit
model, `mirage.cact`, pulled from Hugging Face (`Cactus-Compute/mirage`, with a pinned revision and a SHA-256 check).
- `describe(image)` returns JSON with objects (id, box, mask), Latin-script OCR text, relations and events.
- `extract(image, form)` fills a small typed form with enum, bounded-integer, string and box fields.
- It takes one image per call. It has no free-text prompt and no way to cancel a call.

**How it runs.**
- Its Python dependencies are only `huggingface_hub` and Pillow; there is no PyTorch.
- The engine wheel for Linux aarch64 and Windows x64 passes Cactus's own CI smoke test.
- The Raspberry Pi 5 is untested: IRO's kernel uses 16 KB pages, and nobody has checked whether the engine runs on
  the Cortex-A76.
- The model's size, its licence and its speed are not published. The code and binaries are Apache-2.0.

**Privacy** (checked in the code).
- **Telemetry is on by default,** sent to a Supabase endpoint. Each event carries an install id, versions, the OS and
  CPU architecture, and small counters, but never images, prompts or outputs.
- **Only the CLI and the speech features call `track()`;** Mirage's Python API sends nothing.
- **To switch telemetry off,** set `CACTUS_TELEMETRY=0`, `DO_NOT_TRACK` or `CI`.
- **Each `Mirage()` fetches `config.json` from Hugging Face** unless it is given local weights. Fully offline needs
  `CACTUS_LIB_PATH` and `weights=`.
- The engine can't be audited from the repo, so it should also run with its network blocked, for example with
  systemd `PrivateNetwork=yes`.

**Where it could go.** A separate, killable process, off the reaction path, giving scene facts:
- the optional describer;
- a new MCP tool beside `ask_camera`. LFM2.5-VL stays for free questions;
- typed facts as text input for Laya, but only after an A/B test, because Laya's answers shift on irrelevant wording.

It must never sit in the YuNet, tracker or `/state` path. Two cautions:
- OpenCV frames are BGR, while Mirage treats any array as RGB.
- OCR can read private papers and screens, so turn off its `text` section and never log it.

**Before adopting it:**
- **On the laptop:** whether its DLL loads under application control and beside onnxruntime; that it makes no network
  calls offline; its speed and memory at 320 and 640 px on 1-3 threads; and its quality on the demo set against
  LFM2.5's answers.
- **On the Pi:** the 16 KB-page check, no illegal-instruction crash, and 30 minutes with Mirage pinned to one core
  under the real load, logging fps, `/state` latency, temperature and clock. Also memory with Laya loaded, and that it
  still works with its network blocked.

## Ultralytics: export on the laptop, benchmark first, keep it off the Pi

**Models** (the docs' COCO figures at 640 px):

| Model | Parameters | Score |
|---|---|---|
| YOLOv8n | 3.2 M | 37.3 mAP |
| YOLO11n | 2.6 M | 39.5 mAP |
| YOLO26n | 2.4 M | 40.9 mAP (40.1 NMS-free) |
| YOLO26n-pose | 2.9 M | 57.2 pose mAP |

YOLO27 is unreleased. There is no pretrained face model, and YOLO-World has no nano size.

**Runtime.**
- The `ultralytics` package needs PyTorch, so keep it off the Pi and export on the laptop.
- A default ONNX export (`nms=None`) keeps YOLOv8's `(1, 84, N)` layout, so edgewatch's own decoder works unchanged.
  An NMS-free export would change the layout without any error being raised.
- The pose model needs a small decoder of its own (`(1, 56, N)`).

**The docs' Pi 5 table** (YOLO26n, FP32, 640 px; the docs state neither cooling nor threads, and the current code runs
both ONNX Runtime and NCNN on 4 threads; Claude checked these against the doc):

| Format | ms per image |
|---|---|
| NCNN | 67.0 |
| MNN | 91.9 |
| OpenVINO | 104.6 |
| ONNX | 126.0 |

None of these compare directly with IRO's own 320 px, 1-thread, throttled numbers. NCNN would be a new runtime, and
whether its wheel exists for Python 3.13 on aarch64 is unverified.

**The most promising piece: YOLO26n-pose as the single person-check model.** Nose, eyes and ears give a head
position when the face is turned away; YuNet finds about 31% of turned faces. The keypoints also tell facing from
profile from back, and show a raised hand. The scan's own estimate (not a figure from the docs) puts its cost at 85-120 ms, about that of today's YOLOv8n check.

**Trackers:** Ultralytics' ByteTrack imports torch. Borrow the idea, not the code.

**Skip:** the package on the Pi, YOLOE and YOLO-World, LiteRT and ExecuTorch exports, NMS-free exports, and waving
detection at 2 Hz.

**Licence:** AGPL-3.0, for the code and the weights. That's fine on the user's own robot. Shipping IRO with these
weights would require releasing the source. Copying and changing Ultralytics code into edgewatch would also bring
AGPL section 13: users who reach it over a network must be offered the source. That would matter only if such code
served the public dashboard.

**To benchmark first:**
- give `scripts/export_yolov8n.py` a `--model` option;
- register `yolo26n_320`, `yolo11n_320` and `yolo26n-pose_320` as person models in `bench_vision.yaml`;
- pass criteria on IRO: at most 126 ms per call, at least 36 of the 49 demo frames found, and no extra skipped
  frames;
- for head-position error, a labelled clip from IRO at 2 m or less: seated, turned away, back to the camera, and a
  TV showing people.
