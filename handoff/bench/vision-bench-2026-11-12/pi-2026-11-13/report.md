# IRO vision benchmark

Every number was measured on the machine described under Conditions, except figures marked "published" (taken from their sources), Pi 5 figures marked "estimate", and the face widths in section 5, which are computed from a formula.

## 1. Conditions

- **prepare** not run
- **accuracy** not run
- **speed** 2026-11-13 16:33:31, 1262 s: iro (Linux-6.18.50+rpt-rpi-2712-aarch64-with-glibc2.41, aarch64), Cortex-A76, 4 cores / 4 logical, 4.2 GB RAM; power no power sensor; CPU load 0.0% before the phase; python 3.13.5, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; Pi: model Raspberry Pi 5 Model B Rev 1.0, temp_c 57.3, throttled 0x80000, governor ondemand, page_size 16384
- **detectors** not run
- **person** 2026-11-13 16:54:34, 24 s: iro (Linux-6.18.50+rpt-rpi-2712-aarch64-with-glibc2.41, aarch64), Cortex-A76, 4 cores / 4 logical, 4.2 GB RAM; power no power sensor; CPU load 0.5% before the phase; python 3.13.5, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; Pi: model Raspberry Pi 5 Model B Rev 1.0, temp_c 87.55, throttled 0xe0006, governor ondemand, page_size 16384
- **e2e** 2026-11-13 16:54:59, 2962 s: iro (Linux-6.18.50+rpt-rpi-2712-aarch64-with-glibc2.41, aarch64), Cortex-A76, 4 cores / 4 logical, 4.2 GB RAM; power no power sensor; CPU load 0.0% before the phase; python 3.13.5, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; Pi: model Raspberry Pi 5 Model B Rev 1.0, temp_c 87.55, throttled 0xe0006, governor ondemand, page_size 16384
- **report** 2026-11-13 17:44:22: iro (Linux-6.18.50+rpt-rpi-2712-aarch64-with-glibc2.41, aarch64), Cortex-A76, 4 cores / 4 logical, 4.2 GB RAM; power no power sensor; CPU load 0.0% before the phase; python 3.13.5, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; Pi: model Raspberry Pi 5 Model B Rev 1.0, temp_c 82.6, throttled 0xe0008, governor ondemand, page_size 16384

Every timed loop (each speed row, each end-to-end run) records the power, the CPU frequency and the CPU use around itself, its own process's and the whole machine's; its Flag column says "battery" when it ran on battery and "other load N%" when other processes used 25% of the machine or more. On a Pi each loop also records the real ARM clock before and after it (`vcgencmd measure_clock arm`, arm_mhz in vision_results.json) and `vcgencmd get_throttled` before and after it. The Flag column says "throttled 0x…" when the firmware reported under-voltage, a capped clock, throttling or its soft temperature limit at the end of the loop, and "throttled during 0x…" when such an episode began and ended inside it (a since-boot bit that was clear before the loop). A since-boot bit already set before a loop cannot show a repeat inside it. Rerun flagged rows on AC power (on a Pi: its own supply, cooled) on a quiet machine.

## 2. Emotion classifiers

Accuracy: not run (the accuracy phase)

Speed (batch 1: one face crop from the faces clip, resized by each model) and memory, each model in a fresh process. Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Model | Threads | p50 ms | p95 ms | mean ms | n | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (measured on the Pi) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 deepface | 1 | 3.96 | 4.01 | 3.97 | 1258 | 76 | 96 | 101 | 3.96 measured on the Pi | – | – |
| C1 deepface | 2 | 3.10 | 3.15 | 3.08 | 1619 | 76 | 96 | 101 | 3.10 measured on the Pi | – | – |
| C1 deepface | 4 | 2.87 | 3.20 | 2.91 | 1715 | 76 | 96 | 101 | 2.87 measured on the Pi | – | – |
| C2 ferplus | 1 | 3.64 | 3.69 | 3.65 | 1370 | 76 | 86 | 90 | 3.64 measured on the Pi | – | – |
| C2 ferplus | 2 | 2.20 | 2.23 | 2.20 | 2270 | 76 | 86 | 91 | 2.20 measured on the Pi | – | – |
| C2 ferplus | 4 | 1.57 | 2.27 | 1.67 | 2982 | 76 | 86 | 91 | 1.57 measured on the Pi | – | throttled 0x80008 |
| C3 mini_xception | 1 | 1.59 | 1.61 | 1.59 | 3137 | 76 | 86 | 90 | 1.59 measured on the Pi | – | – |
| C3 mini_xception | 2 | 1.22 | 1.25 | 1.23 | 4070 | 76 | 86 | 91 | 1.22 measured on the Pi | – | – |
| C3 mini_xception | 4 | 1.40 | 1.53 | 1.40 | 3558 | 76 | 86 | 91 | 1.40 measured on the Pi | – | throttled 0x80008 |
| C3 mini_xception_int8 | 1 | 1.44 | 1.47 | 1.45 | 3452 | 76 | 86 | 91 | 1.44 measured on the Pi | 1.10× vs mini_xception | – |
| C3 mini_xception_int8 | 2 | 1.11 | 1.14 | 1.11 | 4489 | 76 | 86 | 91 | 1.11 measured on the Pi | 1.10× vs mini_xception | – |
| C3 mini_xception_int8 | 4 | 1.18 | 1.31 | 1.19 | 4191 | 76 | 87 | 91 | 1.18 measured on the Pi | 1.18× vs mini_xception | throttled 0x80008 |
| C4 ferplus_vgg13 | 1 | 59.46 | 59.64 | 59.49 | 200 | 76 | 143 | 159 | 59.46 measured on the Pi | – | – |
| C4 ferplus_vgg13 | 2 | 34.77 | 49.03 | 37.24 | 200 | 76 | 143 | 159 | 34.77 measured on the Pi | – | throttled 0xe0008 |
| C4 ferplus_vgg13 | 4 | 27.94 | 28.59 | 26.65 | 200 | 76 | 143 | 159 | 27.94 measured on the Pi | – | throttled 0xe0008 |
| C4 ferplus_vgg13_int8 | 1 | 60.31 | 61.78 | 60.19 | 200 | 76 | 110 | 117 | 60.31 measured on the Pi | 0.99× vs ferplus_vgg13 | throttled 0xe0008 |
| C4 ferplus_vgg13_int8 | 2 | 34.23 | 47.51 | 38.36 | 200 | 76 | 110 | 116 | 34.23 measured on the Pi | 1.02× vs ferplus_vgg13 | throttled 0xe0008 |
| C4 ferplus_vgg13_int8 | 4 | 26.42 | 27.38 | 25.92 | 200 | 76 | 110 | 116 | 26.42 measured on the Pi | 1.06× vs ferplus_vgg13 | throttled 0xe0006 |
| C5 mobilenetv3_small | 1 | 5.83 | 5.97 | 5.81 | 861 | 76 | 96 | 99 | 5.83 measured on the Pi | – | throttled 0xe0008 |
| C5 mobilenetv3_small | 2 | 4.14 | 5.77 | 4.30 | 1163 | 76 | 96 | 99 | 4.14 measured on the Pi | – | throttled 0xe0008 |
| C5 mobilenetv3_small | 4 | 4.27 | 5.98 | 4.34 | 1152 | 76 | 96 | 100 | 4.27 measured on the Pi | – | throttled 0xe0008 |
| C5 mobilenetv3_small_int8 | 1 | 2.75 | 2.85 | 2.75 | 1814 | 76 | 92 | 96 | 2.75 measured on the Pi | 2.12× vs mobilenetv3_small | throttled 0xe0008 |
| C5 mobilenetv3_small_int8 | 2 | 2.69 | 2.80 | 2.70 | 1848 | 76 | 92 | 96 | 2.69 measured on the Pi | 1.54× vs mobilenetv3_small | throttled 0xe0008 |
| C5 mobilenetv3_small_int8 | 4 | 2.76 | 2.87 | 2.78 | 1794 | 76 | 93 | 97 | 2.76 measured on the Pi | 1.55× vs mobilenetv3_small | throttled 0xe0008 |
| C6 efficientnet_lite0 | 1 | 20.08 | 20.98 | 20.30 | 247 | 76 | 103 | 111 | 20.08 measured on the Pi | – | throttled 0xe0008 |
| C6 efficientnet_lite0 | 2 | 12.47 | 17.12 | 13.51 | 370 | 76 | 103 | 111 | 12.47 measured on the Pi | – | throttled 0xe0008 |
| C6 efficientnet_lite0 | 4 | 12.01 | 17.41 | 11.44 | 437 | 76 | 103 | 111 | 12.01 measured on the Pi | – | throttled 0xe0008 |
| C6 efficientnet_lite0_int8 | 1 | 7.50 | 7.65 | 7.48 | 668 | 76 | 100 | 107 | 7.50 measured on the Pi | 2.68× vs efficientnet_lite0 | throttled 0xe0008 |
| C6 efficientnet_lite0_int8 | 2 | 5.86 | 7.62 | 6.14 | 814 | 76 | 100 | 107 | 5.86 measured on the Pi | 2.13× vs efficientnet_lite0 | throttled 0xe0008 |
| C6 efficientnet_lite0_int8 | 4 | 5.57 | 7.18 | 5.93 | 842 | 76 | 100 | 107 | 5.57 measured on the Pi | 2.15× vs efficientnet_lite0 | throttled 0xe0006 |
| C7 mobilefacenet | 1 | 28.00 | 28.70 | 27.92 | 200 | 76 | 93 | 102 | 28.00 measured on the Pi | – | throttled 0xe0008 |
| C7 mobilefacenet | 2 | 17.34 | 24.15 | 19.57 | 256 | 76 | 94 | 102 | 17.34 measured on the Pi | – | throttled 0xe0008 |
| C7 mobilefacenet | 4 | 16.59 | 17.76 | 15.65 | 320 | 76 | 94 | 103 | 16.59 measured on the Pi | – | throttled 0xe0008 |
| C7 mobilefacenet_int8 | 1 | 23.49 | 24.07 | 23.39 | 214 | 76 | 90 | 99 | 23.49 measured on the Pi | 1.19× vs mobilefacenet | throttled 0xe0008 |
| C7 mobilefacenet_int8 | 2 | 16.40 | 22.72 | 17.06 | 293 | 76 | 90 | 99 | 16.40 measured on the Pi | 1.06× vs mobilefacenet | throttled 0xe0008 |
| C7 mobilefacenet_int8 | 4 | 14.67 | 20.31 | 15.69 | 319 | 76 | 90 | 100 | 14.67 measured on the Pi | 1.13× vs mobilefacenet | throttled 0xe0008 |
| C8 hsemotion_b0 | 1 | 82.25 | 95.83 | 83.79 | 200 | 76 | 107 | 137 | 82.25 measured on the Pi | – | throttled 0xe0008 |
| C8 hsemotion_b0 | 2 | 55.61 | 66.36 | 57.16 | 200 | 76 | 107 | 137 | 55.61 measured on the Pi | – | throttled 0xe0006 |
| C8 hsemotion_b0 | 4 | 48.13 | 49.30 | 46.66 | 200 | 76 | 107 | 137 | 48.13 measured on the Pi | – | throttled 0xe0006 |

| Model | File MB | Parameters | Precision | Runtime | Trained on | Licence |
|---|---|---|---|---|---|---|
| C1 deepface | 5.95 | 1,485,831 | fp32 | ort | FER2013 7 | MIT |
| C2 ferplus | 0.70 | 169,464 | fp32 | ort | FER+ 8 | no licence (own robot only) |
| C3 mini_xception | 0.24 | 56,215 | fp32 | ort | FER2013 7 | MIT |
| C3 mini_xception_int8 | 0.11 | 59,992 | int8 | ort | FER2013 7 | MIT |
| C4 ferplus_vgg13 | 35.04 | 8,757,710 | fp32 | ort | FER+ 8 | MIT |
| C4 ferplus_vgg13_int8 | 19.30 | 8,761,832 | int8 | ort | FER+ 8 | MIT |
| C5 mobilenetv3_small | 6.11 | 1,518,975 | fp32 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| C5 mobilenetv3_small_int8 | 1.87 | 1,558,993 | int8 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| C6 efficientnet_lite0 | 13.54 | 3,358,967 | fp32 | ort | FER2013 7, fine-tuned here from timm/tf_efficientnet_lite0.in1k | Apache-2.0 |
| C6 efficientnet_lite0_int8 | 3.92 | 3,443,318 | int8 | ort | FER2013 7, fine-tuned here from timm/tf_efficientnet_lite0.in1k | Apache-2.0 |
| C7 mobilefacenet | 4.79 | 1,193,927 | fp32 | ort | RAF-DB 7 | Apache-2.0 (RAF-DB is research-only) |
| C7 mobilefacenet_int8 | 1.36 | 1,194,225 | int8 | ort | RAF-DB 7 | Apache-2.0 (RAF-DB is research-only) |
| C8 hsemotion_b0 | 16.04 | 3,996,789 | fp32 | ort | AffectNet 8 | Apache-2.0 (AffectNet is research-only) |

Mini-Xception's published 66% was chosen on PublicTest+PrivateTest, so its PrivateTest score here is slightly optimistic.
C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) expect colour, aligned, higher-resolution faces, so they carry "not ruled out: colour models scored on a grey test set" instead of a rank.

### Training data and its terms

As recorded in the design and research notes; recheck before any product use.

| Training data | Terms |
|---|---|
| FER2013 | no explicit licence (Kaggle competition data built from web-scraped images; research use; kept in data/ only) |
| FER+ labels | MIT (Microsoft) |
| RAF-DB | research-only (non-commercial, by agreement) |
| AffectNet | research-only (non-commercial, by agreement) |
| ImageNet | ImageNet terms of access (research, non-commercial) |
| WIDER FACE | research-only |
| COCO | annotations CC BY 4.0, images under Flickr's terms |

## 3. Per-class recall and confusion matrices

not run (the accuracy phase)

## 4. Face detectors

WIDER FACE: not run (the detectors phase)

Speed (frame 30 of the faces clip, 640×480) and memory, each model in a fresh process. Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Detector | Detect size | Threads | p50 ms | p95 ms | mean ms | n | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (measured on the Pi) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 yunet | 320 px | 1 | 13.95 | 19.28 | 15.33 | 327 | 76 | 82 | 91 | 13.95 measured on the Pi | – | throttled 0xe0008 |
| D1 yunet | 320 px | 2 | 10.74 | 10.82 | 9.75 | 513 | 76 | 82 | 91 | 10.74 measured on the Pi | – | throttled 0xe0008 |
| D1 yunet | 320 px | 4 | 7.55 | 7.74 | 7.50 | 666 | 76 | 82 | 91 | 7.55 measured on the Pi | – | throttled 0xe0006 |
| D1 yunet | 640 px | 1 | 50.87 | 69.27 | 53.87 | 200 | 76 | 82 | 112 | 50.87 measured on the Pi | – | throttled 0xe0006 |
| D1 yunet | 640 px | 2 | 39.12 | 39.55 | 36.79 | 200 | 76 | 82 | 110 | 39.12 measured on the Pi | – | throttled 0xe0008 |
| D1 yunet | 640 px | 4 | 30.84 | 31.57 | 30.83 | 200 | 76 | 82 | 110 | 30.84 measured on the Pi | – | throttled 0xe0006 |
| D1 yunet_int8 | 320 px | 1 | 97.15 | 100.73 | 97.41 | 200 | 76 | 83 | 89 | 97.15 measured on the Pi | 0.14× vs yunet | throttled 0xe0008 |
| D1 yunet_int8 | 320 px | 2 | 55.54 | 79.04 | 60.51 | 200 | 76 | 83 | 89 | 55.54 measured on the Pi | 0.19× vs yunet | throttled 0xe0008 |
| D1 yunet_int8 | 320 px | 4 | 47.90 | 50.11 | 44.09 | 200 | 76 | 83 | 89 | 47.90 measured on the Pi | 0.16× vs yunet | throttled 0xe0008 |
| D1 yunet_int8 | 640 px | 1 | 359.84 | 367.34 | 360.15 | 167 | 76 | 83 | 101 | 359.84 measured on the Pi | 0.14× vs yunet | throttled 0xe0008 |
| D1 yunet_int8 | 640 px | 2 | 222.83 | 232.39 | 218.11 | 200 | 76 | 83 | 101 | 222.83 measured on the Pi | 0.18× vs yunet | throttled 0xe0006 |
| D1 yunet_int8 | 640 px | 4 | 156.04 | 173.24 | 154.38 | 200 | 76 | 83 | 101 | 156.04 measured on the Pi | 0.20× vs yunet | throttled 0xe0008 |
| D2 mediapipe | 320 px | not settable | 5.34 | 7.33 | 6.01 | 832 | 76 | 161 | 171 | 5.34 measured on the Pi | – | throttled 0xe0008 |
| D2 mediapipe | 640 px | not settable | 5.55 | 7.51 | 6.03 | 830 | 76 | 161 | 173 | 5.55 measured on the Pi | – | throttled 0xe0008 |
| D3 ultraface | native | 1 | 17.60 | 23.78 | 18.65 | 269 | 76 | 89 | 106 | 17.60 measured on the Pi | – | throttled 0xe0008 |
| D3 ultraface | native | 2 | 11.69 | 15.31 | 13.09 | 382 | 76 | 89 | 106 | 11.69 measured on the Pi | – | throttled 0xe0008 |
| D3 ultraface | native | 4 | 12.55 | 12.98 | 12.10 | 414 | 76 | 89 | 106 | 12.55 measured on the Pi | – | throttled 0xe0008 |
| D4 retinaface | 320 px | 1 | 27.55 | 38.52 | 30.08 | 200 | 76 | 90 | 101 | 27.55 measured on the Pi | – | throttled 0xe0008 |
| D4 retinaface | 320 px | 2 | 18.93 | 25.09 | 21.05 | 238 | 76 | 90 | 101 | 18.93 measured on the Pi | – | throttled 0xe0008 |
| D4 retinaface | 320 px | 4 | 19.18 | 25.24 | 18.49 | 271 | 76 | 90 | 101 | 19.18 measured on the Pi | – | throttled 0xe0006 |
| D4 retinaface | 640 px | 1 | 104.97 | 133.22 | 110.62 | 200 | 76 | 90 | 128 | 104.97 measured on the Pi | – | throttled 0xe0008 |
| D4 retinaface | 640 px | 2 | 82.84 | 92.86 | 81.74 | 200 | 76 | 90 | 128 | 82.84 measured on the Pi | – | throttled 0xe0008 |
| D4 retinaface | 640 px | 4 | 70.77 | 75.28 | 67.43 | 200 | 76 | 90 | 128 | 70.77 measured on the Pi | – | throttled 0xe0006 |
| D5 yoloface | native | 1 | 441.77 | 465.61 | 445.09 | 135 | 76 | 103 | 169 | 441.77 measured on the Pi | – | throttled 0xe0008 |
| D5 yoloface | native | 2 | 272.39 | 305.94 | 279.23 | 200 | 76 | 103 | 169 | 272.39 measured on the Pi | – | throttled 0xe0008 |
| D5 yoloface | native | 4 | 203.12 | 209.16 | 203.76 | 200 | 76 | 103 | 169 | 203.12 measured on the Pi | – | throttled 0xe0006 |

| Detector | File MB | Parameters | Precision | Runtime | Landmarks | Trained on | Licence |
|---|---|---|---|---|---|---|---|
| D1 yunet | 0.23 | 53,121 | fp32 | opencv | True | WIDER FACE | MIT |
| D1 yunet_int8 | 0.10 | 53,359 | int8 | opencv | True | WIDER FACE | MIT |
| D2 mediapipe | 0.23 | – | fp16 | mediapipe | False | Google's own data, per its model card | Apache-2.0 |
| D3 ultraface | 1.27 | 281,135 | fp32 | ort | False | WIDER FACE | MIT |
| D4 retinaface | 1.74 | 423,264 | fp32 | ort | True | WIDER FACE | MIT |
| D5 yoloface | 12.25 | 3,047,872 | fp32 | ort | False | WIDER FACE | MIT file; Ultralytics' AGPL-3.0 claim |

## 5. Face width IRO sees

not run (the detectors phase)

## 6. Person detector

Demo recall: the demo frames in which a person was found. Every one contains a person, so it says nothing about false alarms.

| Model | COCO val2017 mAP50-95 | Demo recall | Trained on | Licence |
|---|---|---|---|---|
| P1 yolov8n_hailo_640 | – | 39/49 | COCO | AGPL-3.0 (Ultralytics) |
| P1 yolov8n_640 | 37.3 (published: Ultralytics README, COCO val2017, 640 px) | 39/49 | COCO | AGPL-3.0 (Ultralytics) |
| P1 yolov8n_320 | – | 36/49 | COCO | AGPL-3.0 (Ultralytics) |

Speed on frame 30 of the faces clip (the whole detect call, and session.run alone). Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Model | Threads | p50 ms | p95 ms | mean ms | n | session.run p50 ms | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (measured on the Pi) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 yolov8n_hailo_640 | 1 | 482.09 | 504.71 | 479.42 | 126 | 476.92 | 76 | 104 | 170 | 482.09 measured on the Pi | – | throttled 0xe0008 |
| P1 yolov8n_hailo_640 | 2 | 294.44 | 326.60 | 298.89 | 200 | 289.61 | 76 | 104 | 171 | 294.44 measured on the Pi | – | throttled 0xe0008 |
| P1 yolov8n_hailo_640 | 4 | 215.86 | 223.21 | 216.72 | 200 | 210.20 | 76 | 104 | 172 | 215.86 measured on the Pi | – | throttled 0xe0006 |
| P1 yolov8n_640 | 1 | 486.39 | 514.35 | 482.62 | 125 | 481.51 | 76 | 104 | 170 | 486.39 measured on the Pi | – | throttled 0xe0008 |
| P1 yolov8n_640 | 2 | 293.71 | 322.75 | 297.93 | 200 | 288.66 | 76 | 104 | 170 | 293.71 measured on the Pi | – | throttled 0xe0006 |
| P1 yolov8n_640 | 4 | 214.80 | 220.42 | 215.63 | 200 | 208.96 | 76 | 104 | 171 | 214.80 measured on the Pi | – | throttled 0xe0006 |
| P1 yolov8n_320 | 1 | 126.02 | 149.15 | 126.58 | 200 | 124.12 | 76 | 104 | 122 | 126.02 measured on the Pi | – | throttled 0xe0008 |
| P1 yolov8n_320 | 2 | 83.56 | 83.88 | 77.26 | 200 | 81.58 | 76 | 104 | 123 | 83.56 measured on the Pi | – | throttled 0xe0008 |
| P1 yolov8n_320 | 4 | 54.03 | 54.88 | 54.10 | 200 | 52.00 | 76 | 104 | 123 | 54.03 measured on the Pi | – | throttled 0xe0006 |

## 7. End to end

IRO's camera-service settings (iro-autonomy/systemd/iro-perception.service): 640×480 at 30 fps, faces detected at 320 px on the long side (and at 640 px for comparison; UltraFace and YOLO-face take a fixed input, so they run once, at their native size), 2 OpenCV threads, emotions classified 8 times a second, and the dashboard stream JPEG-encoded 10 times a second at 800 px at most. Clips are decoded as fast as the pipeline runs. The runs share the benchmark's process, so their memory is not shown here: the per-model figures above come from fresh processes.

| Config | Clip | Detect max side | Person check | Frames | ms / frame | fps | CPU % (100 = one core) | Detector p50 ms | Emotion p50 ms | Person p50 ms | Check cost ms / frame | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | eldercare_640x480 | 320 px | – | 1982 | 11.05 | 90.5 | 200 | 10.77 | – | – | – | throttled 0xe0008 |
| emotion | eldercare_640x480 | 320 px | yolov8n_320 every 0.5 s, 2 threads | 1982 | 16.82 | 59.5 | 196 | 10.80 | – | 82.34 | +5.77 | throttled 0xe0006 |
| emotion | eldercare_640x480 | 640 px | – | 1982 | 38.53 | 25.9 | 195 | 39.11 | – | – | – | throttled 0xe0006 |
| emotion | eldercare_640x480 | 640 px | yolov8n_320 every 0.5 s, 2 threads | 1982 | 44.21 | 22.6 | 195 | 39.14 | – | 83.62 | +5.68 | throttled 0xe0008 |
| emotion | faces_640x480 | 320 px | – | 435 | 18.61 | 53.7 | 172 | 10.97 | 6.41 | – | – | throttled 0xe0006 |
| emotion | faces_640x480 | 320 px | yolov8n_320 every 0.5 s, 2 threads | 435 | 26.54 | 37.7 | 176 | 10.09 | 6.42 | 71.66 | +7.93 | throttled 0xe0006 |
| emotion | faces_640x480 | 640 px | – | 435 | 46.15 | 21.7 | 186 | 39.31 | 6.42 | – | – | throttled 0xe0006 |
| emotion | faces_640x480 | 640 px | yolov8n_320 every 0.5 s, 2 threads | 435 | 55.09 | 18.1 | 185 | 38.95 | 6.38 | 83.51 | +8.94 | throttled 0xe0008 |
| emotion_fer | eldercare_640x480 | 320 px | – | 1982 | 7.53 | 132.8 | 128 | 5.31 | – | – | – | throttled 0xe0008 |
| emotion_fer | eldercare_640x480 | 320 px | yolov8n_320 every 0.5 s, 2 threads | 1982 | 12.70 | 78.7 | 147 | 7.17 | – | 65.51 | +5.17 | throttled 0xe0008 |
| emotion_fer | eldercare_640x480 | 640 px | – | 1982 | 7.45 | 134.3 | 129 | 5.43 | 6.39 | – | – | throttled 0xe0008 |
| emotion_fer | eldercare_640x480 | 640 px | yolov8n_320 every 0.5 s, 2 threads | 1982 | 12.70 | 78.7 | 148 | 7.27 | 6.37 | 64.66 | +5.25 | throttled 0xe0008 |
| emotion_fer | faces_640x480 | 320 px | – | 435 | 13.52 | 74.0 | 126 | 5.54 | 4.72 | – | – | throttled 0xe0008 |
| emotion_fer | faces_640x480 | 320 px | yolov8n_320 every 0.5 s, 2 threads | 435 | 23.32 | 42.9 | 144 | 6.61 | 6.20 | 65.75 | +9.80 | throttled 0xe0008 |
| emotion_fer | faces_640x480 | 640 px | – | 435 | 13.72 | 72.9 | 126 | 5.77 | 4.83 | – | – | throttled 0xe0008 |
| emotion_fer | faces_640x480 | 640 px | yolov8n_320 every 0.5 s, 2 threads | 435 | 22.63 | 44.2 | 148 | 6.89 | 6.25 | 62.54 | +8.91 | throttled 0xe0008 |
| retinaface07_ferplus | eldercare_640x480 | 320 px | – | 1982 | 24.73 | 40.4 | 160 | 23.97 | – | – | – | throttled 0xe0008 |
| retinaface07_ferplus | eldercare_640x480 | 640 px | – | 1982 | 87.32 | 11.4 | 158 | 84.94 | – | – | – | throttled 0xe0008 |
| retinaface07_ferplus | faces_640x480 | 320 px | – | 435 | 31.19 | 32.1 | 153 | 23.17 | 6.24 | – | – | throttled 0xe0008 |
| retinaface07_ferplus | faces_640x480 | 640 px | – | 435 | 94.79 | 10.6 | 156 | 87.88 | 6.24 | – | – | throttled 0xe0008 |
| retinaface_efficientnet_lite0 | eldercare_640x480 | 320 px | – | 1982 | 24.65 | 40.6 | 160 | 20.16 | – | – | – | throttled 0xe0006 |
| retinaface_efficientnet_lite0 | eldercare_640x480 | 640 px | – | 1982 | 87.63 | 11.4 | 158 | 84.71 | – | – | – | throttled 0xe0008 |
| retinaface_efficientnet_lite0 | faces_640x480 | 320 px | – | 435 | 45.98 | 21.8 | 135 | 19.38 | 24.98 | – | – | throttled 0xe0008 |
| retinaface_efficientnet_lite0 | faces_640x480 | 640 px | – | 435 | 108.17 | 9.2 | 148 | 82.83 | 28.57 | – | – | throttled 0xe0006 |
| retinaface_hsemotion | eldercare_640x480 | 320 px | – | 1982 | 24.81 | 40.3 | 160 | 24.16 | – | – | – | throttled 0xe0008 |
| retinaface_hsemotion | eldercare_640x480 | 640 px | – | 1982 | 87.37 | 11.4 | 158 | 84.74 | – | – | – | throttled 0xe0006 |
| retinaface_hsemotion | faces_640x480 | 320 px | – | 435 | 101.98 | 9.8 | 115 | 19.51 | 94.91 | – | – | throttled 0xe0008 |
| retinaface_hsemotion | faces_640x480 | 640 px | – | 435 | 166.85 | 6.0 | 130 | 79.33 | 97.67 | – | – | throttled 0xe0008 |
| ultraface_mini_xception | eldercare_640x480 | native | – | 1982 | 15.25 | 65.6 | 171 | 15.09 | – | – | – | throttled 0xe0008 |
| ultraface_mini_xception | faces_640x480 | native | – | 435 | 18.16 | 55.1 | 160 | 14.87 | 2.88 | – | – | throttled 0xe0006 |
| yoloface_mobilenetv3_small | eldercare_640x480 | native | – | 1982 | 285.59 | 3.5 | 188 | 279.66 | – | – | – | throttled 0xe0006 |
| yoloface_mobilenetv3_small | faces_640x480 | native | – | 435 | 295.45 | 3.4 | 185 | 279.34 | 9.05 | – | – | throttled 0xe0008 |
| yunet07_ferplus | eldercare_640x480 | 320 px | – | 1982 | 11.53 | 86.8 | 200 | 10.84 | – | – | – | throttled 0xe0008 |
| yunet07_ferplus | eldercare_640x480 | 640 px | – | 1982 | 38.86 | 25.7 | 195 | 39.12 | – | – | – | throttled 0xe0006 |
| yunet07_ferplus | faces_640x480 | 320 px | – | 435 | 18.07 | 55.3 | 170 | 10.87 | 6.31 | – | – | throttled 0xe0008 |
| yunet07_ferplus | faces_640x480 | 640 px | – | 435 | 45.43 | 22.0 | 184 | 38.74 | 6.31 | – | – | throttled 0xe0006 |
| yunet_mobilefacenet | eldercare_640x480 | 320 px | – | 1982 | 11.60 | 86.2 | 200 | 10.83 | – | – | – | throttled 0xe0006 |
| yunet_mobilefacenet | eldercare_640x480 | 640 px | – | 1982 | 39.08 | 25.6 | 195 | 39.31 | – | – | – | throttled 0xe0006 |
| yunet_mobilefacenet | faces_640x480 | 320 px | – | 435 | 35.37 | 28.3 | 131 | 8.45 | 34.12 | – | – | throttled 0xe0008 |
| yunet_mobilefacenet | faces_640x480 | 640 px | – | 435 | 64.12 | 15.6 | 156 | 39.08 | 41.15 | – | – | throttled 0xe0006 |

Real time, as IRO's camera delivers frames: each clip played at 30 fps, IRO's camera rate, whatever its own rate (a 15-fps clip plays at twice its speed), with the same settings, and a frame the pipeline is too late for skipped, as from a live camera. CPU % is the pipeline's process over the clip (100 = one core); CPU ms per camera frame spreads that CPU time over every frame of the clip, read or skipped. It includes decoding the file, skipped frames too, and leaves out the dashboard's HTTP API, which the benchmark does not start. The thread count is OpenCV's (YuNet) and the ONNX Runtime face detector's (RetinaFace); MediaPipe keeps its own threads, and the emotion model its 1. The person check, where a row has one, runs in the pipeline's own thread, as in the throughput rows, so a frame it delays is skipped; in a thread of its own, as proposed for IRO, the pipeline would read some of those frames and use a little more CPU than shown. Compare its skipped frames with the row above it.

| Config | Clip | Detect max side | OpenCV threads | min_face_px | Person check | Frames read | Frames skipped | CPU % (100 = one core) | CPU ms per camera frame | Detector p50 ms | Emotion p50 ms | Person p50 ms | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion_fer | eldercare_640x480 | 320 px | 1 | 34 | – | 1982 | 0 | 28 | 9.55 | 6.80 | – | – | – |
| emotion_fer | eldercare_640x480 | 320 px | 2 | 34 | – | 1982 | 0 | 30 | 10.16 | 6.72 | – | – | – |
| emotion_fer | faces_640x480 | 320 px | 1 | 34 | – | 435 | 0 | 36 | 12.34 | 6.69 | 5.62 | – | – |
| emotion_fer | faces_640x480 | 320 px | 2 | 34 | – | 435 | 0 | 37 | 12.55 | 6.66 | 5.57 | – | – |
| retinaface07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | – | 1982 | 0 | 92 | 30.53 | 28.39 | – | – | throttled 0xe0008 |
| retinaface07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 1694 | 288 | 98 | 32.73 | 27.52 | – | 98.45 | throttled 0xe0008 |
| retinaface07_ferplus | eldercare_640x480 | 320 px | 2 | 34 | – | 1982 | 0 | 101 | 33.65 | 19.29 | – | – | throttled 0xe0008 |
| retinaface07_ferplus | faces_640x480 | 320 px | 1 | 34 | – | 411 | 24 | 102 | 34.07 | 28.61 | 4.48 | – | throttled 0xe0008 |
| retinaface07_ferplus | faces_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 341 | 94 | 102 | 34.25 | 28.18 | 4.39 | 104.81 | throttled 0xe0008 |
| retinaface07_ferplus | faces_640x480 | 320 px | 2 | 34 | – | 435 | 0 | 122 | 40.48 | 19.59 | 4.53 | – | throttled 0xe0008 |
| yunet07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | – | 1982 | 0 | 47 | 15.76 | 12.50 | – | – | – |
| yunet07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 1845 | 137 | 62 | 20.84 | 12.65 | – | 97.09 | – |
| yunet07_ferplus | eldercare_640x480 | 320 px | 2 | 34 | – | 1982 | 0 | 65 | 21.68 | 9.31 | – | – | – |
| yunet07_ferplus | faces_640x480 | 320 px | 1 | 34 | – | 435 | 0 | 57 | 19.03 | 13.42 | 4.44 | – | throttled 0xe0008 |
| yunet07_ferplus | faces_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 392 | 43 | 70 | 23.17 | 12.77 | 4.14 | 97.17 | – |
| yunet07_ferplus | faces_640x480 | 320 px | 2 | 34 | – | 435 | 0 | 72 | 24.02 | 9.03 | 5.22 | – | throttled 0xe0008 |

## 8. How the Pi estimates were made

Measured on the Pi itself (Raspberry Pi 5 Model B Rev 1.0): every latency above is this Pi's own, so no factor or band applies. Its yolov8n_640 session.run p50 at 4 threads, with ONNX Runtime's default settings (spinning on), was 205.81 ms; Ultralytics publish 198.69 ms.
- For comparison, not used for the factor: yolov8n_640 through OrtDetector (spinning off, as the person check runs beside the pipeline), session.run p50 208.96 ms at 4 threads.
- The anchor's own timing is flagged (throttled 0xe0006), and every Pi estimate in this report inherits it: rerun the speed phase on AC power on a quiet machine.

## 9. What waits for the Pi run and for a colour test set

- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are not ruled out: colour models scored on a grey test set. Any choice involving them stays provisional until a labelled colour set (for example a recording on IRO's camera) is added through the same command.
- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same command reruns with the real ones.
