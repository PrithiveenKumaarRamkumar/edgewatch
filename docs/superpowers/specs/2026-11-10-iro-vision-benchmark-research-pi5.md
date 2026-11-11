# IRO vision benchmark: research notes on Pi 5 runtimes and speeds

Written on 2026-11-10 on the second laptop by a research agent, as input to
[the design](2026-11-10-iro-vision-benchmark-design.md). Kept as reported, apart from this header
and the paragraph about the scripts. Sizes, versions and links were true that day: recheck them
before relying on them.

**Note on the OpenBenchmarking rows:** openbenchmarking.org blocks automated fetches, and the
agent read those pages through the mirror host `mail.openbenchmarking.org` instead. That script
is not kept, and those rows should be checked in a browser before anyone relies on them.

I found published, measured Pi 5 CPU numbers for YOLOv8n at 640 and for MobileNet-class classifiers. I found none for YuNet, MediaPipe BlazeFace, RetinaFace-MobileNet0.25 or UltraFace, and none for YOLOv8n at 320; for those the nearest real data is from a Pi 4B. All wheels needed for Bookworm (Python 3.11) and Trixie (Python 3.13) exist except tflite-runtime on 3.13. No single laptop-to-Pi factor holds: measured ratios run from 0.6× to 5.7× depending on runtime and precision.

Everything was checked on 2026-11-10. Wheel facts come from the PyPI file listings and wheel metadata. I also read inside the aarch64 wheels with HTTP range requests (file list, OpenCV type stubs, ELF headers), about 3 MB in total and no full wheel. openbenchmarking.org and browser.geekbench.com block automated fetches; I read OpenBenchmarking through its mirror host mail.openbenchmarking.org, and could not read Geekbench Browser at all. Nothing in the repo was changed.

## 1. Wheels for Raspberry Pi OS 64-bit

Bookworm is Debian 12 (Python 3.11.2, glibc 2.36); Trixie is Debian 13 (Python 3.13.5, glibc 2.41) [P2]. Every platform tag below (manylinux 2_17, 2_27, 2_28, 2_34) works on both.

| Package | Newest | Python 3.11 aarch64 wheels | Python 3.13 aarch64 wheels | Platform tag | Size |
|---|---|---|---|---|---|
| onnxruntime | 1.31.1 (2026-10-26) | cp311, 1.15.0 to 1.31.1 | cp313, 1.20.0 to 1.31.1 | manylinux_2_28_aarch64 | 21.4 MB |
| opencv-python-headless | 5.0.0.93 (2026-07-02); newest 4.x is 4.14.0.94 (2026-07-28) | cp37-abi3, one wheel for any CPython 3.7+ | same wheel | manylinux2014_aarch64; also manylinux_2_28 from 4.13.0.90 | 35.4 / 38.1 MB (4.14), 36.5 / 39.6 MB (5.0) |
| mediapipe | 1.2.2 (2026-11-03) | 0.10.5–0.10.9 (cp38–cp311); 0.10.13, .14, .15, .18 (cp39–cp312); 1.0.0–1.2.2 (py3-none) | only 1.0.0–1.2.2 (py3-none) | manylinux2014 for 0.10.x, manylinux_2_28 for 1.x | 33.1 MB (0.10.18), 40.3 MB (1.2.2) |
| ai-edge-litert | 2.3.0 (2026-10-06) | cp311 from 1.1.0 | cp313 from 2.1.0 (2025-12-17) | manylinux_2_17 (1.1–1.4), manylinux_2_27 (2.x) | 14.4 MB |
| tflite-runtime | 2.14.0 (2023-10-03), the last release | cp311 in 2.14.0 only | none | manylinux_2_34_aarch64 | 2.3 MB |

- **mediapipe gaps:** there is no Linux aarch64 wheel for 0.10.10, 0.10.11, 0.10.20, 0.10.21 or 0.10.30–0.10.35. The newest line (1.x) does have one, tagged py3-none, so any Python 3 can install it; Python 3.13 is listed as supported from 1.1.0.
- **onnxruntime:** 1.31.1 declares Requires-Python >=3.11; cp310 wheels were dropped at 1.24.1.
- **tflite-runtime:** Google's migration page says to replace it with `ai-edge-litert` and import `from ai_edge_litert.interpreter import Interpreter` [P3].

**YuNet is in the OpenCV wheel.** `class FaceDetectorYN` (and `FaceRecognizerSF`) appears in the type stubs of the aarch64 wheels 4.12.0.88, 4.14.0.94 (both platform tags) and 5.0.0.93. The `create(model, config, input_size, score_threshold, nms_threshold, top_k, backend_id, target_id)` signature is the same in all three. The stubs are generated from the compiled module, but I did not import it on an aarch64 machine.

**Problems that would stop or skew an install on the Pi:**

1. **pip picks OpenCV 5.** `pip install opencv-python-headless` installs 5.0.0.93 because it carries no pre-release marker.
   - The YuNet README says the 2023mar model has a fixed input shape. That is fine on 4.x, but OpenCV 5's ONNX Runtime engine needs the new dynamic-shape `face_detection_yunet_2026may.onnx` [P4].
   - The 5.0.0.93 wheel bundles no ONNX Runtime. On the 5.x branch, the default engine (ENGINE_AUTO) resolves to OpenCV's own engine [P5].
   - The YuNet timings I found were measured on 4.x, and the opencv_zoo demo asserts >=4.10. Pinning `opencv-python-headless>=4.10,<5` keeps results comparable.
2. **numpy conflict.** OpenCV 4.12.0.88 and later require numpy>=2 (4.12 also caps it below 2.3). mediapipe 0.10.18 requires numpy<2, plus jax, jaxlib and protobuf<5. So mediapipe 0.10.18 on Bookworm needs OpenCV 4.11.0.86 or older. mediapipe 1.x does not pin numpy.
3. **Two OpenCV packages.** mediapipe (both 0.10.x and 1.x) depends on `opencv-contrib-python`, the GUI build. OpenCV's own package description says "SELECT ONLY ONE OF THEM… all the packages use the same namespace (cv2)". Install one OpenCV distribution only, or install mediapipe with `--no-deps`.
4. **MediaPipe API.** The 0.10.35 and 1.x wheels contain only the Tasks API, a Python wrapper over a 123 MB `libmediapipe.so`. The old `mp.solutions.face_detection` is in 0.10.18 but gone in 1.x. Code against `mediapipe.tasks.python.vision.FaceDetector`, which exists in both. Its model is `blaze_face_short_range.tflite` (229,746 bytes, float16, 128×128) [P8].
5. **venv required.** From Bookworm on, pip refuses to install into the system Python (PEP 668), so use a venv [P6].
6. **16 KB memory pages are not a problem.** The Pi 5 default kernel (`kernel_2712.img`) uses 16 KB pages [P7].
   - I checked how every shared library loads in the aarch64 wheels of onnxruntime 1.31.1, opencv-python-headless 4.14.0.94 (including its 15 bundled libraries), mediapipe 1.2.2, ai-edge-litert 2.3.0 and tflite-runtime 2.14.0.
   - Every load segment is aligned to at least 64 KB (mediapipe's to 2 MB), so all of them can load on a 16 KB kernel.
   - If something does fail at runtime, the fallback is `kernel=kernel8.img`, which boots a 4 KB-page kernel.

## 2. Published, measured Pi 5 CPU latency

Source kinds: **FP** is first-party (vendor, maintainer or author); **R** is reproducible third-party (code or logs public); **A** is anecdotal.

| Model | Pi 5 result | Runtime | Threads | Input | Precision | Source | Kind |
|---|---|---|---|---|---|---|---|
| YOLOv8n | **94.28 ms** | NCNN (Ultralytics export) | ncnn default (4) | 640 | FP32 export; ncnn computes in FP16 by default on this CPU | [B1] [B2] | FP, inference only |
| YOLOv8n | **198.69 ms** | ONNX Runtime | ORT default (4 physical cores) | 640 | FP32 | [B1] | FP |
| YOLOv8n | 380.67 TFLite; 508.61 PyTorch; 704.70 OpenVINO (ms) | as named | default | 640 | FP32 | [B1] | FP |
| YOLO11n | 147.20 ms | ONNX | default | 640 | FP32 | [B1] current docs, Ultralytics 8.4.14 | FP |
| YOLO26n | 125.99 ONNX / 67.03 NCNN (ms) | as named | default | 640 | FP32 | [B1], Ultralytics 8.4.108 | FP |
| YOLO11n | 156.84 ONNX, 80.93 OpenVINO, 115.83 MNN, 292.1 NCNN (ms; the NCNN figure looks anomalous) | Ultralytics benchmark log | not stated | 640 | not stated | [B10] | R |
| YOLOv8n | 20.0 FPS, about 50 ms | ncnn C++ | not stated | 640 | not stated | [B9]; Pi 5 overclocked to 2.9 GHz | R |
| YOLOv8n | about 12 fps | ncnn | – | 640 | – | Seeed bar chart quoted in [B11] | A |
| **YOLOv8n at 320** | none found | – | – | – | – | – | **unverified** |
| MobileNetV2 | **10.52 ms (4T), 16.38 ms (1T)** | ncnn benchncnn | 4 / 1 | 224 | FP32 model, FP16 compute | [B3] Pi 5 section, added Sep 2023, refreshed Dec 2023 | FP-hosted, user-contributed |
| MobileNetV2 | 12.35 ms | ncnn 20230517 via Phoronix Test Suite | 4 | 224 | same | [B4] Debian 12, 16 KB kernel | R |
| MobileNetV2 | 20.52 FP32 / 10.17 FP16 / 11.90 uint8 (ms) | XNNPACK end-to-end benchmark | 4 | 224 | as labelled | [B5] Ubuntu 24.04, one run | R |
| MobileNetV2 | 5.73 ± 0.27 ms (11 results) | MNN 3.4 | 4 | 224 | MNN default precision=2, i.e. FP16 where the build supports it [B17] | [B6] aggregate | R |
| **MobileNetV3-Small** | **7.49 FP32 / 4.05 FP16 / 3.34 uint8 (ms)** | XNNPACK end-to-end | 4 | 224 | as labelled | [B5] one run | R |
| MobileNetV3-Large | 7.35 ms (4T), 11.80 (1T); 8.71 (Test Suite) | ncnn ("mobilenet_v3" has 960-channel layers, so Large) | 4 / 1 | 224 | FP16 compute | [B3] [B4] | FP-hosted / R |
| EfficientNet-B0 (not Lite0) | 12.33 ms (4T), 24.20 (1T); 14.08 (Test Suite) | ncnn | 4 / 1 | 224 | FP16 compute | [B3] [B4] | FP-hosted / R |
| **EfficientNet-Lite0** | about 18 ms | TFLite | not stated | 224 | int8 | [B16], no method given | A, **unverified** |
| MobileNet v1 1.0 | 18.68 float / 5.77 uint8 (ms) | TFLite 2022-05-18 benchmark tool | 4 | 224 | as labelled | [B5] | R |
| MobileNet v1 1.0 | 16.22 ± 1.49 float / 16.41 ± 0.84 uint8 (ms), 21 results each | LiteRT 2024-10-15 | 4 | 224 | as labelled | [B6] aggregate | R |
| SSD-MobileNet v2 / v1-0.75 (detection) | 23.5 / 16.9 ms | tflite_runtime, `invoke()` only | 4 | 300 | uint8 (inferred from file sizes) | [B8] | R |
| BlazeFace, MediaPipe runtime | none found | – | – | – | – | – | **unverified** |
| BlazeFace, ncnn's benchmark model | 1.47 ms (4T) / 3.02 (1T); 1.59 (Test Suite) | ncnn | 4 / 1 | 128 | FP16 compute | [B3] [B4]; model provenance undocumented | proxy |
| YuNet, RetinaFace-MobileNet0.25, UltraFace | none found on Pi 5 | – | – | – | – | – | **unverified** |

No MLPerf result exists for a Pi 5 CPU as far as I could find.

**Nearest measured data for the missing face detectors (Pi 4B, not Pi 5):**

| Model | Result | Conditions | Source |
|---|---|---|---|
| YuNet 2023mar | 6.23 ms mean fp32; 6.68 ms int8 | OpenCV 4.10 DNN on CPU, 160×120, includes pre- and post-processing, threads not stated | [B12] FP |
| YuNet (author's C++ library) | 7.91 / 32.98 / 125.47 ms at 160×120 / 320×240 / 640×480 | 4 threads | [B13] FP |
| UltraFace slim / RFB | 29 / 35 ms on 1 core; 9.5 / 11 ms on 4 cores | MNN int8, 320×240, Pi 4B at 1.5 GHz | [B14] FP |
| RetinaFace-MobileNet0.25 (official MXNet model) | 46 ms on 1 core; 15 ms on 4 cores | same as above | [B14] FP |
| UltraFace slim-320 / RFB-320 | ncnn 26 / 23 FPS, MNN 65 / 56 FPS, OpenCV 40 / 35 FPS | Pi 4 overclocked to 1950 MHz | [B9] R |
| RetinaFace-MobileNet0.25 | 61.2 ms at 640×480 on an RK3399 (2× Cortex-A72); 5.5 ms multi-thread / 17.2 ms single on an i7-6700K | TVM | [B15] Table 5, FP, not a Pi |
| BlazeFace short-range | 2.94 ms CPU on a Pixel 6, whole pipeline | MediaPipe | [P8] FP, not a Pi |

**Pi 4 to Pi 5 speed-ups (first-party):** YOLOv8n ONNX 560.04 → 198.69 ms (2.8×) and NCNN 414.73 → 94.28 ms (4.4×) [B1]; Geekbench 6 2.25× single-core and 2.2× multi-core [B11]; uint8 TFLite SSD 112.6 → 23.5 ms (4.8×) [B8].

**Estimates derived from those factors (not measured, label them as estimates):**
- YuNet at 160×120: about 2.2–2.8 ms.
- UltraFace slim / RFB, MNN int8: about 2.0–4.3 / 2.3–5.0 ms.
- RetinaFace-MobileNet0.25, MNN int8 at 320×240: about 3.1–6.8 ms.
- YOLOv8n at 320 (the 640 figures divided by 3–4): about 50–66 ms with ONNX Runtime, 24–31 ms with NCNN.

## 3. Pi 5 vs i7-1065G7

| System | Geekbench 6 single | Geekbench 6 multi | Notes | Source |
|---|---|---|---|---|
| Pi 5, 4 KB pages | 764 ± 6 | 1604 ± 22 | Geekbench 6.2, about 100 runs, active cooler | [B11] FP |
| Pi 5, 16 KB pages | 774 ± 6 | 1588 ± 63 | same | [B11] FP |
| Pi 5 (Jeff Geerling) | 833 | 1805 | single result | [C1] |
| Pi 5 after the 9 Dec 2024 Pi OS updates | 904 | 2164 | single result | [C1] |
| i7-1065G7, Surface Laptop 3 | 1651 | 5408 | Geekbench 6.7.1, one laptop | [C2] |
| i7-1065G7, aggregate | 1599 | 4357 | sample and method not stated | [C3] |
| Geekbench Browser processor charts | – | – | blocked to automated fetches | **unverified** |

The laptop is **1.8–2.2× faster single-core and 2.0–3.4× faster multi-core**.

The i7-1065G7 has 4 cores / 8 threads, 1.3 GHz base at 15 W (12–25 W configurable), 3.9 GHz turbo, 8 MB cache, AVX-512 with DL Boost (VNNI), and 58.3 GB/s memory bandwidth [C4]. The Pi 5's CPU reports FP16 arithmetic and the int8 dot-product instructions, but not the newer int8 matrix (i8mm), bf16 or SVE extensions [C6].

**Same benchmark suite on both machines.** All rows are Phoronix Test Suite runs (OpenBenchmarking), which use 4 threads on the Pi and 8 on the laptop [B7]. Laptop rows are averages of several public results unless stated.

| Suite | Model | i7-1065G7 (ms) | Pi 5 (ms) | Pi 5 / laptop |
|---|---|---|---|---|
| TFLite 2022, FP32 | MobileNet v1 | 6.15 (7 results) | 18.68 (one run) | 3.0× |
| LiteRT 2024, FP32 | MobileNet v1 | 6.86 (5 results) | 16.22 (21 results) | 2.4× |
| LiteRT, uint8 | COCO SSD MobileNet v1 | 8.72 | 22.27 | 2.6× |
| TFLite 2022, uint8 | MobileNet v1 quant | 9.79 | 6.12 | **0.63×** (the Pi is faster) |
| ncnn 20220729 on both | resnet18 / yolov4-tiny / efficientnet-b0 | 12 / 30 / 8.7 | 23 / 52 / 19.6 | 1.9× / 1.7× / 2.3× |
| ncnn (laptop 20220729, Pi 20230517), single runs [C5] [B4] | mobilenet-v2 / v3-Large / blazeface / shufflenet-v2 | 5.50 / 4.34 / 1.41 / 4.74 | 12.35 / 8.71 / 1.59 / 3.36 | 2.2× / 2.0× / 1.1× / 0.7× |
| MNN 3.4, default precision | MobileNetV2 / mobilenetV3 / MobileNet v1 | 4.17 / 1.84 / 4.85 | 5.73 / 1.94 / 7.25 | 1.4× / 1.1× / 1.5× |
| XNNPACK FP32 (different code versions on the two machines) | MobileNetV2 / V3-Small | 4.05 / 1.49 | 20.52 / 7.49 | 5.1× / 5.0× |
| XNNPACK, Pi FP16 vs laptop FP32 | V3-Small | 1.49 | 4.05 | 2.7× |
| XNNPACK int8 | MobileNetV2 | 2.07 | 11.90 | 5.7× |

**How far to trust a laptop-to-Pi factor:**

- **One global factor: not at all.** For the same small CNNs the ratio runs from 0.6× to 5.7×. The Geekbench multi-core ratio of 2–3.4× predicts FP32 TFLite/LiteRT reasonably (2.4–3.0× measured), and little else.
- **FP16 favours the Pi.** ncnn turns FP16 storage and arithmetic on by default [B3], and the Pi's CPU has hardware FP16. MNN uses FP16 by default where the build supports it [B17]. The laptop has no fast FP16 path: XNNPACK FP16 MobileNetV2 takes 7.28 ms on it against 4.05 ms in FP32, while on the Pi FP16 halves the time. So ncnn and MNN show only a 1–2.3× gap. Do not apply those ratios to FP32 ONNX Runtime or OpenCV DNN.
- **int8 has no transferable factor.** ONNX Runtime uses the AVX-512 VNNI int8 kernels on the laptop and the dot-product kernels on the Pi. Its faster int8 matrix kernels need i8mm, which the Pi's CPU lacks [C7]. Measured int8 ratios range from 0.63× to 5.7×, so an int8 speed-up seen on the laptop says nothing about the Pi.
- **ONNX Runtime has no direct pair.** I found no same-model ONNX Runtime run on both chips (**unverified**). ONNX Runtime defaults to one thread per physical core, which is 4 on both machines [C7]; the Test Suite laptop runs used 8 threads on Linux, while the user's laptop is on Windows.
- **Versions, power and cooling move the numbers.**
  - On the same laptop, ncnn 20210525 → 20220729 took resnet50 from 106 to 30 ms.
  - Pi OS updates moved Pi 5 Geekbench multi-core from 1805 to 2164.
  - The laptop's 15 W limit makes boost clocks fade under sustained load.
  - With only a heatsink the Pi 5 throttles to 1.5 GHz; with the active cooler it did not throttle [C6].
- **Suggested practice (my synthesis):** take a separate factor per runtime and precision from an anchor that has a published Pi 5 number. Run the same anchor on the laptop and use factor = Pi time / laptop time. Candidate anchors are YOLOv8n ONNX 640 (198.69 ms), YOLOv8n NCNN 640 (94.28 ms), LiteRT MobileNet v1 float (16–19 ms) and ncnn's mobilenet_v2 benchmark (10.52 ms). Apply the factor only within that runtime and precision, and quote a ±30–50% band.

## 4. Face-detector sources for ONNX Runtime or OpenCV

| Detector | Where | Files (bytes) | Code licence | Weights licence and caveats |
|---|---|---|---|---|
| YuNet | opencv_zoo `models/face_detection_yunet`; Hugging Face `opencv/face_detection_yunet` [F11] | 2023mar.onnx 232,589; int8 100,416; int8bq 122,489; 2026may (dynamic shape) 229,738 | repo Apache-2.0 | MIT (model folder LICENSE, Shiqi Yu) |
| RetinaFace-MobileNet0.25 | biubug6/Pytorch_Retinaface [F1] | `mobilenet0.25_Final.pth` on Google Drive / Baidu (size there unverified); the py-feat mirror copy is 1,786,259 [F2]. The repo's `convert_to_onnx.py` needs PyTorch and exports a fixed 640×640 input. | MIT | MIT |
| RetinaFace, ready ONNX | yakhyo/retinaface-pytorch release v0.0.1 [F3] | `retinaface_mv1_0.25.onnx` 1,736,694 (author's own retrained weights) | MIT | MIT |
| RetinaFace, ready ONNX | Hugging Face amd/retinaface [F4] | `weights/RetinaFace_int.onnx` 1,767,506 (quantized for AMD's Ryzen AI, built from biubug6's code, 640×640) | Apache-2.0 | Apache-2.0; how it runs on plain ONNX Runtime CPU is unverified |
| UltraFace (Linzaer) | repo `models/onnx` [F5] | RFB-320 1,270,727; RFB-320_simplified 1,114,081; RFB-320_without_postprocessing 1,163,666; RFB-640 1,588,012; slim-320 1,195,330; slim-320_simplified 1,047,549; slim-320_without_postprocessing 1,088,269 | MIT | MIT |
| YOLOv8n-face (derronqi) | Google Drive link in the README [F6] | size **unverified** | GPL-3.0 | Ultralytics says all models trained with its software are AGPL-3.0 by default and closed commercial use needs an Enterprise licence [F9] |
| YOLOv8n-face (akanametov) | release 1.0.0 [F7] | `yolov8n-face.onnx` 12,715,424; `.pt` 6,389,512 (also yolov10n/11n/12n-face.onnx, 9.3–10.6 MB) | GPL-3.0 | same Ultralytics caveat |
| YOLOv8n-face (lindevs) | release 1.0.1 [F8] | `yolov8n-face-lindevs.onnx` 12,250,955; `.pt` 6,281,321 | MIT licence file | trained from Ultralytics YOLOv8 weights, so Ultralytics' AGPL claim conflicts with the MIT label |
| SCRFD (InsightFace) | releases v0.7 / model-zoo [F10] | `det_500m.onnx` 2,524,817 inside buffalo_sc.zip (14,969,382) or buffalo_s.zip; `det_10g.onnx` 16,923,827 inside buffalo_l.zip (288,621,354). Standalone OneDrive checkpoints: sizes unverified. | code MIT (no licence file detected by GitHub) | "non-commercial research purposes only"; the model-zoo page says this applies to all models |

All of these are trained on the WIDER FACE dataset; I did not assess the dataset's own terms. MediaPipe's BlazeFace model file is listed in section 1; I did not check its model-card licence.

## Not verified

- Any measured Pi 5 latency for YuNet, MediaPipe BlazeFace, RetinaFace-MobileNet0.25, UltraFace, YOLOv8n at 320, or EfficientNet-Lite0 (anecdotal only).
- An ONNX Runtime same-model comparison between the Pi 5 and the i7-1065G7.
- Geekbench Browser aggregates for either chip.
- Download sizes of the derronqi weights, the SCRFD OneDrive files and the biubug6 Google Drive file.
- Whether any of these wheels actually imports and runs on a Pi; I only did static checks.
- System libraries that mediapipe 1.x and `opencv-contrib-python` may need on Pi OS Lite.
- Which MobileNetV3 variant MNN's benchmark uses, and where ncnn's blazeface benchmark model comes from.
- That Ultralytics' NCNN figures actually ran in FP16; this is inferred from ncnn's defaults.

The scripts that checked the wheels are in [`handoff/tools/research/`](../../../handoff/tools/research/):
`wheels.py` (PyPI listings), `remote_zip.py` (reads wheel contents without a full download) and
`elf_align.py` (16 KB page check). `ob_perf.py`, which read the OpenBenchmarking rows, was left out
of the repo (see the note at the top).

## Sources

**Packaging**
- [P2] https://qa.debian.org/madison.php?package=python3-defaults+glibc&s=bookworm,trixie
- [P3] https://developers.google.com/edge/litert/migration
- [P4] https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- [P5] https://github.com/opencv/opencv/blob/5.x/modules/dnn/include/opencv2/dnn/dnn.hpp
- [P6] https://www.raspberrypi.com/documentation/computers/os.html
- [P7] https://www.raspberrypi.com/documentation/linux/kernel/building.html
- [P8] https://developers.google.com/edge/mediapipe/solutions/vision/face_detector
- PyPI listings: https://pypi.org/simple/onnxruntime/ and the same path for each other package.

**Benchmarks**
- [B1] https://github.com/ultralytics/ultralytics/blob/v8.3.0/docs/en/guides/raspberry-pi.md and https://docs.ultralytics.com/guides/raspberry-pi/
- [B2] https://github.com/ultralytics/ultralytics/blob/v8.3.0/ultralytics/utils/benchmarks.py
- [B3] https://github.com/Tencent/ncnn/blob/master/benchmark/README.md and https://github.com/Tencent/ncnn/blob/master/src/option.cpp
- [B4] https://openbenchmarking.org/result/2404281-NE-TESTNCNNC38
- [B5] https://openbenchmarking.org/result/2411044-NE-KUBUNTU2446
- [B6] https://openbenchmarking.org/test/pts/litert and the pages for /tensorflow-lite, /mnn, /ncnn, /xnnpack
- [B7] https://github.com/phoronix-test-suite/test-profiles
- [B8] https://github.com/aallan/benchmarking-ml-on-the-edge and https://www.hackster.io/news/benchmarking-tensorflow-and-tensorflow-lite-on-raspberry-pi-5-b9156d58a6a2
- [B9] https://github.com/Qengineering/YoloV8-ncnn-Raspberry-Pi-4 and https://github.com/Qengineering/Face-detection-Raspberry-Pi-32-64-bits
- [B10] https://learnopencv.com/yolo11-on-raspberry-pi/
- [B11] https://www.raspberrypi.com/news/benchmarking-raspberry-pi-5/
- [B12] https://github.com/opencv/opencv_zoo/blob/main/benchmark/README.md
- [B13] https://github.com/ShiqiYu/libfacedetection
- [B14] https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB
- [B15] https://arxiv.org/abs/1905.00641
- [B16] https://zbotic.in/image-classification-on-edge-device-mobilenet-and-pi-5/
- [B17] https://github.com/alibaba/MNN/blob/master/benchmark/benchmark.cpp

**CPU comparison**
- [C1] https://github.com/geerlingguy/sbc-reviews/issues/21
- [C2] https://www.notebookcheck.net/Intel-Core-i7-1065G7-Laptop-Processor-Ice-Lake.423851.0.html
- [C3] https://nanoreview.net/en/cpu/intel-core-i7-1065g7
- [C4] https://www.intel.com/content/www/us/en/products/sku/196597/intel-core-i71065g7-processor-8m-cache-up-to-3-90-ghz/specifications.html
- [C5] https://openbenchmarking.org/result/2208136-NE-ICELAKENN94
- [C6] https://www.cnx-software.com/2023/11/05/raspberry-pi-5-review-raspberry-pi-os-bookworm-benchmarks-power-consumption/
- [C7] https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/mlas/lib/platform.cpp and https://onnxruntime.ai/docs/performance/tune-performance/threading.html

**Face detectors**
- [F1] https://github.com/biubug6/Pytorch_Retinaface
- [F2] https://huggingface.co/py-feat/retinaface
- [F3] https://github.com/yakhyo/retinaface-pytorch/releases/tag/v0.0.1
- [F4] https://huggingface.co/amd/retinaface
- [F5] https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/tree/master/models/onnx
- [F6] https://github.com/derronqi/yolov8-face
- [F7] https://github.com/akanametov/yolo-face/releases/tag/1.0.0
- [F8] https://github.com/lindevs/yolov8-face/releases/tag/1.0.1
- [F9] https://www.ultralytics.com/license
- [F10] https://github.com/deepinsight/insightface (README "License", `model_zoo/`, `detection/scrfd/`, releases/tag/v0.7)
- [F11] https://huggingface.co/opencv/face_detection_yunet
