# IRO vision benchmark

Every number was measured on the machine described under Conditions, except figures marked "published" (taken from their sources), Pi 5 figures marked "estimate", and the face widths in section 5, which are computed from a formula.

## 1. Conditions

- **prepare** 2026-11-12 15:34:28, 1 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 11.6% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **accuracy** 2026-11-12 15:34:30, 530 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 33.3% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **speed** 2026-11-12 15:43:20, 907 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 20.2% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **detectors** 2026-11-12 15:58:28, 2185 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 13.4% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **person** 2026-11-12 16:34:54, 19 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 17.0% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **e2e** 2026-11-12 16:35:14, 1610 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 18.3% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **report** 2026-11-12 17:02:05: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 100%, plan Balanced; CPU load 18.0% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors

Every timed loop (each speed row, each end-to-end run) records the power, the CPU frequency and the CPU use around itself, its own process's and the whole machine's; its Flag column says "battery" when it ran on battery and "other load N%" when other processes used 25% of the machine or more. Rerun flagged rows on AC power on a quiet machine.

## 2. Emotion classifiers

FER2013 PrivateTest (3,589 faces, the original 7 labels) and the FER+ majority labels of the same rows (3,137 faces without contempt, 7 classes, for every model).

| Model | FER2013 macro-F1 rank | FER+ macro-F1 rank | FER2013 accuracy | FER2013 macro-F1 | FER+ accuracy | FER+ macro-F1 | FER+ faces | FER+ 8-class accuracy | FER+ 8-class macro-F1 | int8 vs fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 deepface | 5 | 9 | 55.8% | 0.545 | 57.2% | 0.481 | 3137 | – | – | – |
| C2 ferplus | 7 | 1 | 61.1% | 0.525 | 88.0% | 0.766 | 3137 | 87.7% | 0.726 | – |
| C3 mini_xception | 3 | 8 | 65.5% | 0.636 | 67.3% | 0.566 | 3137 | – | – | – |
| C3 mini_xception_int8 | 2 | 7 | 66.1% | 0.641 | 67.1% | 0.568 | 3137 | – | – | FER2013 +0.6 pp, FER+ -0.2 pp |
| C4 ferplus_vgg13 | 9 | 2 | 56.8% | 0.474 | 83.9% | 0.714 | 3137 | 83.5% | 0.638 | – |
| C4 ferplus_vgg13_int8 | 8 | 3 | 56.9% | 0.475 | 83.8% | 0.705 | 3137 | 83.4% | 0.630 | FER2013 +0.0 pp, FER+ -0.1 pp |
| C5 mobilenetv3_small | 1 | 4 | 67.3% | 0.661 | 68.5% | 0.602 | 3137 | – | – | – |
| C5 mobilenetv3_small_int8 | 10 | 10 | 17.0% | 0.097 | 9.2% | 0.059 | 3137 | – | – | FER2013 -50.3 pp, FER+ -59.3 pp |
| C6 efficientnet_lite0 | 4 | 5 | 63.8% | 0.580 | 69.3% | 0.601 | 3137 | – | – | – |
| C6 efficientnet_lite0_int8 | 6 | 6 | 62.5% | 0.538 | 70.1% | 0.575 | 3137 | – | – | FER2013 -1.4 pp, FER+ +0.8 pp |
| C7 mobilefacenet | not ruled out: colour models scored on a grey test set | not ruled out: colour models scored on a grey test set | 45.6% | 0.339 | 62.8% | 0.430 | 3137 | – | – | – |
| C7 mobilefacenet_int8 | not ruled out: colour models scored on a grey test set | not ruled out: colour models scored on a grey test set | 45.0% | 0.333 | 63.7% | 0.428 | 3137 | – | – | FER2013 -0.7 pp, FER+ +0.8 pp |
| C8 hsemotion_b0 | not ruled out: colour models scored on a grey test set | not ruled out: colour models scored on a grey test set | 54.5% | 0.508 | 59.5% | 0.507 | 3137 | 57.3% | 0.438 | – |

Ranks are by macro-F1 within each label set; there is no combined rank. Each label set favours the models trained on it: FER+ the FER+-trained C2 and C4, FER2013 the FER2013-trained C1, C3, C5 and C6. FER+ scores every model on one common basis: the 3,137 rows FER+ kept that are not contempt, over 7 classes (an 8-class model's contempt column is dropped and each row renormalised), so 7- and 8-class models are ranked on the same rows and classes. The FER+ 8-class columns score the 8-class models on all 3,153 rows FER+ kept, over 8 classes with contempt; they are not ranked.

Score quality (Laya reads the whole score list; the decider gates on a 45% top probability):

| Model | FER2013 mean top p | FER2013 norm. entropy | FER2013 ECE | FER+ mean top p | FER+ norm. entropy | FER+ ECE |
|---|---|---|---|---|---|---|
| C1 deepface | 0.838 | 0.214 | 0.280 | 0.846 | 0.205 | 0.274 |
| C2 ferplus | 0.813 | 0.250 | 0.202 | 0.836 | 0.223 | 0.044 |
| C3 mini_xception | 0.715 | 0.387 | 0.060 | 0.730 | 0.369 | 0.057 |
| C3 mini_xception_int8 | 0.715 | 0.385 | 0.054 | 0.730 | 0.367 | 0.059 |
| C4 ferplus_vgg13 | 0.810 | 0.254 | 0.242 | 0.829 | 0.230 | 0.018 |
| C4 ferplus_vgg13_int8 | 0.810 | 0.254 | 0.242 | 0.829 | 0.230 | 0.018 |
| C5 mobilenetv3_small | 0.686 | 0.482 | 0.030 | 0.700 | 0.467 | 0.035 |
| C5 mobilenetv3_small_int8 | 0.387 | 0.820 | 0.218 | 0.385 | 0.822 | 0.293 |
| C6 efficientnet_lite0 | 0.599 | 0.585 | 0.039 | 0.615 | 0.568 | 0.078 |
| C6 efficientnet_lite0_int8 | 0.589 | 0.598 | 0.043 | 0.605 | 0.580 | 0.095 |
| C7 mobilefacenet | 0.815 | 0.253 | 0.358 | 0.824 | 0.240 | 0.196 |
| C7 mobilefacenet_int8 | 0.818 | 0.250 | 0.369 | 0.828 | 0.238 | 0.191 |
| C8 hsemotion_b0 | 0.684 | 0.423 | 0.139 | 0.694 | 0.410 | 0.101 |

- Normalised entropy: each face's entropy over the classes divided by ln(classes), averaged: 0 puts all the probability on one class, 1 spreads it evenly.
- ECE (expected calibration error): the faces binned by top probability into 15 equal-width bins; the gap between each bin's accuracy and its mean top probability, weighted by its share of the faces: 0 means a 70% answer is right 70% of the time.

Speed (batch 1: one face crop from the faces clip, resized by each model) and memory, each model in a fresh process. Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Model | Threads | p50 ms | p95 ms | mean ms | n | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (anchored at 4 threads) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 deepface | 1 | 3.72 | 6.55 | 4.22 | 1182 | 64 | 78 | 83 | 5.2 (2.6–7.8) estimate | – | – |
| C1 deepface | 2 | 4.57 | 6.46 | 4.56 | 1096 | 65 | 78 | 83 | 6.4 (3.2–9.6) estimate | – | – |
| C1 deepface | 4 | 4.27 | 5.77 | 4.35 | 1148 | 65 | 79 | 84 | 6.0 (3.0–9.0) estimate | – | – |
| C2 ferplus | 1 | 1.90 | 3.14 | 2.12 | 2350 | 65 | 73 | 76 | 2.7 (1.3–4.0) estimate | – | – |
| C2 ferplus | 2 | 1.80 | 3.85 | 2.17 | 2301 | 65 | 74 | 77 | 2.5 (1.3–3.8) estimate | – | – |
| C2 ferplus | 4 | 2.29 | 3.79 | 2.42 | 2067 | 65 | 74 | 77 | 3.2 (1.6–4.8) estimate | – | – |
| C3 mini_xception | 1 | 0.89 | 1.78 | 1.09 | 4594 | 65 | 72 | 75 | 1.3 (0.6–1.9) estimate | – | – |
| C3 mini_xception | 2 | 1.16 | 2.51 | 1.42 | 3506 | 65 | 73 | 76 | 1.6 (0.8–2.5) estimate | – | – |
| C3 mini_xception | 4 | 1.68 | 2.75 | 1.78 | 2807 | 65 | 73 | 76 | 2.4 (1.2–3.5) estimate | – | – |
| C3 mini_xception_int8 | 1 | 2.96 | 5.49 | 3.44 | 1454 | 65 | 72 | 76 | needs the Pi run | 0.30× vs mini_xception | – |
| C3 mini_xception_int8 | 2 | 3.31 | 6.45 | 4.11 | 1216 | 64 | 73 | 77 | needs the Pi run | 0.35× vs mini_xception | – |
| C3 mini_xception_int8 | 4 | 3.52 | 6.58 | 4.05 | 1234 | 64 | 73 | 77 | needs the Pi run | 0.48× vs mini_xception | – |
| C4 ferplus_vgg13 | 1 | 30.10 | 46.01 | 32.21 | 200 | 65 | 106 | 139 | 42.4 (21.2–63.6) estimate | – | – |
| C4 ferplus_vgg13 | 2 | 22.36 | 41.80 | 26.49 | 200 | 64 | 107 | 139 | 31.5 (15.7–47.2) estimate | – | – |
| C4 ferplus_vgg13 | 4 | 23.97 | 29.00 | 22.67 | 221 | 65 | 107 | 140 | 33.7 (16.9–50.6) estimate | – | – |
| C4 ferplus_vgg13_int8 | 1 | 27.31 | 44.24 | 29.54 | 200 | 64 | 90 | 112 | needs the Pi run | 1.10× vs ferplus_vgg13 | – |
| C4 ferplus_vgg13_int8 | 2 | 21.17 | 40.98 | 25.14 | 200 | 65 | 91 | 113 | needs the Pi run | 1.06× vs ferplus_vgg13 | – |
| C4 ferplus_vgg13_int8 | 4 | 23.30 | 28.31 | 21.39 | 234 | 65 | 92 | 114 | needs the Pi run | 1.03× vs ferplus_vgg13 | – |
| C5 mobilenetv3_small | 1 | 2.03 | 4.05 | 2.45 | 2037 | 64 | 79 | 83 | 2.9 (1.4–4.3) estimate | – | – |
| C5 mobilenetv3_small | 2 | 3.44 | 5.34 | 3.60 | 1387 | 65 | 79 | 84 | 4.8 (2.4–7.3) estimate | – | – |
| C5 mobilenetv3_small | 4 | 3.60 | 5.83 | 3.81 | 1310 | 65 | 80 | 84 | 5.1 (2.5–7.6) estimate | – | – |
| C5 mobilenetv3_small_int8 | 1 | 5.77 | 11.52 | 7.05 | 710 | 64 | 78 | 84 | needs the Pi run | 0.35× vs mobilenetv3_small | – |
| C5 mobilenetv3_small_int8 | 2 | 7.98 | 12.85 | 8.48 | 590 | 65 | 79 | 84 | needs the Pi run | 0.43× vs mobilenetv3_small | – |
| C5 mobilenetv3_small_int8 | 4 | 8.60 | 11.26 | 8.56 | 584 | 65 | 80 | 85 | needs the Pi run | 0.42× vs mobilenetv3_small | – |
| C6 efficientnet_lite0 | 1 | 7.15 | 11.80 | 8.11 | 616 | 64 | 88 | 108 | 10.1 (5.0–15.1) estimate | – | – |
| C6 efficientnet_lite0 | 2 | 8.12 | 12.78 | 8.64 | 579 | 65 | 89 | 109 | 11.4 (5.7–17.1) estimate | – | – |
| C6 efficientnet_lite0 | 4 | 8.50 | 12.75 | 9.00 | 556 | 65 | 89 | 109 | 12.0 (6.0–17.9) estimate | – | – |
| C6 efficientnet_lite0_int8 | 1 | 7.79 | 12.75 | 8.75 | 571 | 64 | 83 | 88 | needs the Pi run | 0.92× vs efficientnet_lite0 | – |
| C6 efficientnet_lite0_int8 | 2 | 10.24 | 15.74 | 10.95 | 457 | 64 | 84 | 89 | needs the Pi run | 0.79× vs efficientnet_lite0 | – |
| C6 efficientnet_lite0_int8 | 4 | 10.56 | 16.97 | 11.50 | 435 | 65 | 84 | 90 | needs the Pi run | 0.80× vs efficientnet_lite0 | – |
| C7 mobilefacenet | 1 | 31.31 | 46.28 | 33.28 | 200 | 64 | 78 | 87 | 44.1 (22.0–66.1) estimate | – | – |
| C7 mobilefacenet | 2 | 27.20 | 41.14 | 29.19 | 200 | 64 | 79 | 87 | 38.3 (19.1–57.4) estimate | – | – |
| C7 mobilefacenet | 4 | 23.55 | 35.25 | 25.61 | 200 | 64 | 79 | 87 | 33.1 (16.6–49.7) estimate | – | – |
| C7 mobilefacenet_int8 | 1 | 16.27 | 31.11 | 20.23 | 248 | 64 | 76 | 83 | needs the Pi run | 1.92× vs mobilefacenet | – |
| C7 mobilefacenet_int8 | 2 | 16.27 | 37.73 | 21.58 | 232 | 64 | 77 | 84 | needs the Pi run | 1.67× vs mobilefacenet | other load 26% |
| C7 mobilefacenet_int8 | 4 | 18.67 | 25.70 | 19.19 | 261 | 65 | 77 | 84 | needs the Pi run | 1.26× vs mobilefacenet | – |
| C8 hsemotion_b0 | 1 | 32.96 | 45.95 | 35.04 | 200 | 64 | 91 | 121 | 46.4 (23.2–69.6) estimate | – | – |
| C8 hsemotion_b0 | 2 | 32.77 | 47.49 | 33.54 | 200 | 65 | 92 | 122 | 46.1 (23.1–69.2) estimate | – | – |
| C8 hsemotion_b0 | 4 | 33.32 | 43.33 | 33.51 | 200 | 64 | 92 | 122 | 46.9 (23.4–70.3) estimate | – | – |

| Model | File MB | Parameters | Precision | Runtime | Trained on | Licence |
|---|---|---|---|---|---|---|
| C1 deepface | 5.95 | 1,485,831 | fp32 | ort | FER2013 7 | MIT |
| C2 ferplus | 0.70 | 169,464 | fp32 | ort | FER+ 8 | no licence (own robot only) |
| C3 mini_xception | 0.24 | 56,215 | fp32 | ort | FER2013 7 | MIT |
| C3 mini_xception_int8 | 0.11 | 59,992 | int8 | ort | FER2013 7 | MIT |
| C4 ferplus_vgg13 | 35.04 | 8,757,710 | fp32 | ort | FER+ 8 | MIT |
| C4 ferplus_vgg13_int8 | 19.30 | 8,761,832 | int8 | ort | FER+ 8 | MIT |
| C5 mobilenetv3_small | 6.11 | 1,518,975 | fp32 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| C5 mobilenetv3_small_int8 | 1.87 | 1,559,129 | int8 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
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

Recall per class, FER2013 (original labels):

| Model | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| C1 deepface | 40.9% | 47.3% | 40.7% | 76.1% | 38.7% | 70.4% | 58.8% |
| C2 ferplus | 47.9% | 18.2% | 13.6% | 90.6% | 33.7% | 78.6% | 88.5% |
| C3 mini_xception | 58.2% | 63.6% | 42.2% | 87.1% | 50.5% | 74.3% | 68.8% |
| C3 mini_xception_int8 | 60.7% | 61.8% | 43.0% | 87.5% | 51.5% | 75.0% | 67.9% |
| C4 ferplus_vgg13 | 38.9% | 20.0% | 5.9% | 88.2% | 24.6% | 74.0% | 92.3% |
| C4 ferplus_vgg13_int8 | 38.7% | 20.0% | 5.9% | 88.1% | 24.9% | 74.0% | 92.5% |
| C5 mobilenetv3_small | 55.6% | 58.2% | 45.5% | 86.9% | 57.4% | 74.8% | 72.4% |
| C5 mobilenetv3_small_int8 | 59.3% | 0.0% | 45.1% | 6.0% | 0.8% | 1.0% | 2.9% |
| C6 efficientnet_lite0 | 48.9% | 23.6% | 38.6% | 88.4% | 53.5% | 70.4% | 71.2% |
| C6 efficientnet_lite0_int8 | 48.3% | 9.1% | 35.0% | 87.6% | 50.3% | 70.0% | 72.7% |
| C7 mobilefacenet | 10.0% | 10.9% | 2.1% | 75.8% | 27.8% | 75.7% | 68.1% |
| C7 mobilefacenet_int8 | 8.8% | 12.7% | 1.7% | 76.8% | 23.7% | 72.1% | 70.1% |
| C8 hsemotion_b0 | 49.7% | 58.2% | 41.5% | 77.6% | 47.1% | 40.1% | 53.2% |

Recall per class, FER+ majority labels, the common 7-class basis (rows without contempt; an 8-class model's contempt column dropped):

| Model | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| C1 deepface | 53.8% | 38.9% | 53.0% | 76.8% | 36.5% | 68.4% | 45.8% |
| C2 ferplus | 85.0% | 33.3% | 56.6% | 94.3% | 70.6% | 89.1% | 92.5% |
| C3 mini_xception | 71.1% | 55.6% | 63.9% | 88.0% | 52.3% | 76.5% | 51.7% |
| C3 mini_xception_int8 | 71.4% | 55.6% | 63.9% | 88.0% | 52.6% | 77.3% | 50.6% |
| C4 ferplus_vgg13 | 71.1% | 38.9% | 33.7% | 91.9% | 51.3% | 87.6% | 95.2% |
| C4 ferplus_vgg13_int8 | 70.7% | 33.3% | 33.7% | 91.7% | 52.3% | 87.6% | 95.0% |
| C5 mobilenetv3_small | 75.5% | 55.6% | 69.9% | 87.1% | 57.3% | 76.3% | 52.7% |
| C5 mobilenetv3_small_int8 | 57.9% | 0.0% | 55.4% | 5.9% | 0.0% | 1.3% | 2.5% |
| C6 efficientnet_lite0 | 65.9% | 38.9% | 71.1% | 89.0% | 58.6% | 73.2% | 56.6% |
| C6 efficientnet_lite0_int8 | 68.5% | 16.7% | 69.9% | 88.4% | 53.4% | 74.5% | 60.6% |
| C7 mobilefacenet | 17.2% | 22.2% | 3.6% | 78.7% | 41.4% | 82.1% | 67.0% |
| C7 mobilefacenet_int8 | 15.8% | 22.2% | 2.4% | 79.8% | 38.5% | 80.3% | 70.6% |
| C8 hsemotion_b0 | 61.2% | 77.8% | 95.2% | 79.3% | 64.3% | 38.4% | 46.0% |

Recall per class, FER+ majority labels, the 8-class models on all 8 classes (not ranked):

| Model | neutral | happy | surprise | sad | angry | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|
| C2 ferplus | 92.5% | 94.3% | 89.1% | 70.6% | 85.0% | 33.3% | 56.6% | 31.2% |
| C4 ferplus_vgg13 | 95.2% | 91.9% | 87.6% | 51.3% | 71.1% | 38.9% | 33.7% | 6.2% |
| C4 ferplus_vgg13_int8 | 95.0% | 91.7% | 87.6% | 52.3% | 70.7% | 33.3% | 33.7% | 6.2% |
| C8 hsemotion_b0 | 42.8% | 76.4% | 38.4% | 64.1% | 61.2% | 77.8% | 95.2% | 6.2% |

#### C1 deepface, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 201 | 4 | 79 | 40 | 90 | 14 | 63 |
| disgust | 17 | 26 | 5 | 1 | 4 | 0 | 2 |
| fear | 54 | 2 | 215 | 29 | 107 | 44 | 77 |
| happy | 30 | 3 | 52 | 669 | 41 | 15 | 69 |
| sad | 63 | 5 | 98 | 63 | 230 | 7 | 128 |
| surprise | 12 | 0 | 49 | 22 | 13 | 293 | 27 |
| neutral | 41 | 0 | 59 | 53 | 95 | 10 | 368 |

#### C1 deepface, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 147 | 3 | 55 | 23 | 20 | 6 | 19 |
| disgust | 6 | 7 | 3 | 0 | 1 | 1 | 0 |
| fear | 8 | 0 | 44 | 3 | 4 | 19 | 5 |
| happy | 32 | 1 | 46 | 686 | 39 | 26 | 63 |
| sad | 32 | 12 | 107 | 37 | 140 | 3 | 53 |
| surprise | 10 | 1 | 72 | 10 | 11 | 271 | 21 |
| neutral | 99 | 4 | 136 | 72 | 256 | 24 | 499 |

#### C2 ferplus, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 235 | 1 | 8 | 9 | 35 | 20 | 183 |
| disgust | 16 | 10 | 0 | 2 | 15 | 0 | 12 |
| fear | 61 | 2 | 72 | 21 | 103 | 83 | 186 |
| happy | 5 | 0 | 1 | 796 | 6 | 24 | 47 |
| sad | 16 | 1 | 4 | 19 | 200 | 8 | 346 |
| surprise | 6 | 0 | 10 | 37 | 4 | 327 | 32 |
| neutral | 3 | 0 | 1 | 28 | 32 | 8 | 554 |

#### C2 ferplus, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 232 | 0 | 4 | 5 | 8 | 4 | 20 |
| disgust | 6 | 6 | 0 | 1 | 1 | 2 | 2 |
| fear | 2 | 1 | 47 | 0 | 4 | 24 | 5 |
| happy | 8 | 0 | 0 | 842 | 3 | 19 | 21 |
| sad | 14 | 3 | 8 | 7 | 271 | 1 | 80 |
| surprise | 4 | 0 | 12 | 6 | 1 | 353 | 20 |
| neutral | 8 | 0 | 1 | 16 | 41 | 16 | 1008 |

#### C2 ferplus, FER+ 8-class: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | neutral | happy | surprise | sad | angry | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|
| neutral | 1008 | 16 | 16 | 41 | 8 | 0 | 1 | 0 |
| happy | 21 | 842 | 19 | 3 | 8 | 0 | 0 | 0 |
| surprise | 20 | 6 | 353 | 1 | 4 | 0 | 11 | 1 |
| sad | 80 | 7 | 1 | 271 | 14 | 3 | 8 | 0 |
| angry | 20 | 5 | 4 | 8 | 232 | 0 | 4 | 0 |
| disgust | 2 | 1 | 2 | 1 | 6 | 6 | 0 | 0 |
| fear | 5 | 0 | 24 | 4 | 2 | 1 | 47 | 0 |
| contempt | 7 | 0 | 0 | 2 | 2 | 0 | 0 | 5 |

#### C3 mini_xception, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 286 | 6 | 52 | 17 | 71 | 10 | 49 |
| disgust | 13 | 35 | 2 | 2 | 1 | 1 | 1 |
| fear | 67 | 4 | 223 | 28 | 95 | 64 | 47 |
| happy | 20 | 1 | 14 | 766 | 29 | 18 | 31 |
| sad | 68 | 3 | 56 | 32 | 300 | 7 | 128 |
| surprise | 10 | 2 | 55 | 23 | 4 | 309 | 13 |
| neutral | 28 | 2 | 34 | 38 | 81 | 12 | 431 |

#### C3 mini_xception, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 194 | 7 | 43 | 9 | 10 | 6 | 4 |
| disgust | 6 | 10 | 2 | 0 | 0 | 0 | 0 |
| fear | 8 | 2 | 53 | 4 | 2 | 13 | 1 |
| happy | 21 | 1 | 11 | 786 | 20 | 28 | 26 |
| sad | 42 | 14 | 80 | 12 | 201 | 6 | 29 |
| surprise | 7 | 1 | 67 | 10 | 2 | 303 | 6 |
| neutral | 105 | 6 | 86 | 43 | 261 | 26 | 563 |

#### C3 mini_xception_int8, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 298 | 5 | 50 | 17 | 67 | 8 | 46 |
| disgust | 14 | 34 | 2 | 2 | 1 | 1 | 1 |
| fear | 66 | 4 | 227 | 22 | 94 | 66 | 49 |
| happy | 19 | 1 | 14 | 769 | 27 | 19 | 30 |
| sad | 67 | 3 | 62 | 30 | 306 | 6 | 120 |
| surprise | 9 | 2 | 54 | 25 | 3 | 312 | 11 |
| neutral | 32 | 1 | 32 | 39 | 84 | 13 | 425 |

#### C3 mini_xception_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 195 | 6 | 41 | 9 | 12 | 6 | 4 |
| disgust | 6 | 10 | 2 | 0 | 0 | 0 | 0 |
| fear | 8 | 2 | 53 | 3 | 2 | 14 | 1 |
| happy | 20 | 1 | 13 | 786 | 17 | 29 | 27 |
| sad | 43 | 13 | 80 | 12 | 202 | 6 | 28 |
| surprise | 6 | 1 | 66 | 10 | 2 | 306 | 5 |
| neutral | 114 | 5 | 90 | 44 | 259 | 26 | 552 |

#### C4 ferplus_vgg13, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 191 | 3 | 1 | 30 | 30 | 23 | 213 |
| disgust | 14 | 11 | 0 | 7 | 11 | 0 | 12 |
| fear | 40 | 5 | 31 | 38 | 80 | 104 | 230 |
| happy | 1 | 0 | 0 | 775 | 4 | 18 | 81 |
| sad | 9 | 0 | 1 | 19 | 146 | 8 | 411 |
| surprise | 5 | 0 | 2 | 42 | 5 | 308 | 54 |
| neutral | 3 | 0 | 0 | 25 | 15 | 5 | 578 |

#### C4 ferplus_vgg13, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 194 | 5 | 0 | 15 | 3 | 16 | 40 |
| disgust | 4 | 7 | 0 | 1 | 2 | 2 | 2 |
| fear | 2 | 0 | 28 | 2 | 7 | 36 | 8 |
| happy | 1 | 0 | 0 | 821 | 3 | 12 | 56 |
| sad | 8 | 1 | 4 | 16 | 197 | 2 | 156 |
| surprise | 2 | 0 | 0 | 14 | 0 | 347 | 33 |
| neutral | 3 | 0 | 0 | 14 | 30 | 5 | 1038 |

#### C4 ferplus_vgg13, FER+ 8-class: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | neutral | happy | surprise | sad | angry | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|
| neutral | 1038 | 14 | 5 | 30 | 3 | 0 | 0 | 0 |
| happy | 56 | 821 | 12 | 3 | 1 | 0 | 0 | 0 |
| surprise | 33 | 14 | 347 | 0 | 2 | 0 | 0 | 0 |
| sad | 156 | 16 | 2 | 197 | 8 | 1 | 4 | 0 |
| angry | 40 | 15 | 16 | 3 | 194 | 5 | 0 | 0 |
| disgust | 2 | 1 | 2 | 2 | 4 | 7 | 0 | 0 |
| fear | 8 | 2 | 36 | 7 | 2 | 0 | 28 | 0 |
| contempt | 11 | 0 | 0 | 1 | 3 | 0 | 0 | 1 |

#### C4 ferplus_vgg13_int8, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 190 | 3 | 1 | 29 | 31 | 23 | 214 |
| disgust | 15 | 11 | 0 | 7 | 10 | 0 | 12 |
| fear | 39 | 5 | 31 | 36 | 84 | 104 | 229 |
| happy | 1 | 0 | 0 | 774 | 4 | 18 | 82 |
| sad | 10 | 0 | 1 | 18 | 148 | 8 | 409 |
| surprise | 5 | 0 | 3 | 42 | 4 | 308 | 54 |
| neutral | 3 | 0 | 0 | 25 | 15 | 4 | 579 |

#### C4 ferplus_vgg13_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 193 | 5 | 0 | 14 | 4 | 16 | 41 |
| disgust | 5 | 6 | 0 | 1 | 2 | 2 | 2 |
| fear | 2 | 0 | 28 | 2 | 7 | 36 | 8 |
| happy | 1 | 0 | 0 | 819 | 3 | 12 | 58 |
| sad | 8 | 1 | 4 | 14 | 201 | 2 | 154 |
| surprise | 2 | 0 | 0 | 14 | 0 | 347 | 33 |
| neutral | 3 | 1 | 0 | 14 | 31 | 5 | 1036 |

#### C4 ferplus_vgg13_int8, FER+ 8-class: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | neutral | happy | surprise | sad | angry | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|
| neutral | 1036 | 14 | 5 | 31 | 3 | 1 | 0 | 0 |
| happy | 58 | 819 | 12 | 3 | 1 | 0 | 0 | 0 |
| surprise | 33 | 14 | 347 | 0 | 2 | 0 | 0 | 0 |
| sad | 154 | 14 | 2 | 201 | 8 | 1 | 4 | 0 |
| angry | 41 | 14 | 16 | 4 | 193 | 5 | 0 | 0 |
| disgust | 2 | 1 | 2 | 2 | 5 | 6 | 0 | 0 |
| fear | 8 | 2 | 36 | 7 | 2 | 0 | 28 | 0 |
| contempt | 11 | 0 | 0 | 1 | 3 | 0 | 0 | 1 |

#### C5 mobilenetv3_small, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 273 | 1 | 48 | 17 | 87 | 9 | 56 |
| disgust | 11 | 32 | 4 | 1 | 3 | 2 | 2 |
| fear | 63 | 2 | 240 | 13 | 105 | 48 | 57 |
| happy | 14 | 0 | 17 | 764 | 30 | 16 | 38 |
| sad | 42 | 0 | 60 | 23 | 341 | 5 | 123 |
| surprise | 14 | 0 | 46 | 22 | 10 | 311 | 13 |
| neutral | 23 | 1 | 27 | 29 | 83 | 10 | 453 |

#### C5 mobilenetv3_small, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 206 | 3 | 35 | 6 | 17 | 4 | 2 |
| disgust | 4 | 10 | 4 | 0 | 0 | 0 | 0 |
| fear | 4 | 1 | 58 | 3 | 3 | 11 | 3 |
| happy | 20 | 0 | 19 | 778 | 18 | 20 | 38 |
| sad | 28 | 10 | 83 | 12 | 220 | 2 | 29 |
| surprise | 11 | 0 | 61 | 6 | 4 | 302 | 12 |
| neutral | 76 | 1 | 88 | 31 | 292 | 28 | 574 |

#### C5 mobilenetv3_small_int8, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 291 | 0 | 183 | 11 | 1 | 1 | 4 |
| disgust | 35 | 0 | 18 | 0 | 0 | 1 | 1 |
| fear | 268 | 0 | 238 | 9 | 1 | 5 | 7 |
| happy | 439 | 0 | 356 | 53 | 9 | 11 | 11 |
| sad | 304 | 0 | 247 | 20 | 5 | 5 | 13 |
| surprise | 188 | 0 | 216 | 3 | 1 | 4 | 4 |
| neutral | 337 | 0 | 243 | 15 | 4 | 9 | 18 |

#### C5 mobilenetv3_small_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 158 | 0 | 107 | 4 | 1 | 2 | 1 |
| disgust | 9 | 0 | 7 | 1 | 0 | 1 | 0 |
| fear | 36 | 0 | 46 | 1 | 0 | 0 | 0 |
| happy | 458 | 0 | 352 | 53 | 9 | 9 | 12 |
| sad | 192 | 0 | 173 | 9 | 0 | 4 | 6 |
| surprise | 175 | 0 | 210 | 2 | 1 | 5 | 3 |
| neutral | 601 | 0 | 409 | 32 | 8 | 13 | 27 |

#### C6 efficientnet_lite0, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 240 | 1 | 49 | 23 | 95 | 19 | 64 |
| disgust | 20 | 13 | 2 | 5 | 9 | 2 | 4 |
| fear | 55 | 1 | 204 | 24 | 120 | 52 | 72 |
| happy | 12 | 0 | 19 | 777 | 19 | 16 | 36 |
| sad | 40 | 1 | 48 | 37 | 318 | 8 | 142 |
| surprise | 10 | 0 | 52 | 24 | 15 | 293 | 22 |
| neutral | 16 | 1 | 21 | 37 | 92 | 13 | 446 |

#### C6 efficientnet_lite0, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 180 | 1 | 48 | 11 | 23 | 6 | 4 |
| disgust | 7 | 7 | 1 | 1 | 1 | 0 | 1 |
| fear | 5 | 0 | 59 | 2 | 4 | 13 | 0 |
| happy | 13 | 0 | 22 | 795 | 12 | 24 | 27 |
| sad | 23 | 3 | 69 | 22 | 225 | 3 | 39 |
| surprise | 8 | 0 | 60 | 11 | 9 | 290 | 18 |
| neutral | 59 | 2 | 51 | 47 | 284 | 30 | 617 |

#### C6 efficientnet_lite0_int8, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 237 | 0 | 55 | 19 | 69 | 13 | 98 |
| disgust | 27 | 5 | 8 | 3 | 6 | 1 | 5 |
| fear | 57 | 1 | 185 | 24 | 115 | 55 | 91 |
| happy | 15 | 0 | 19 | 770 | 23 | 16 | 36 |
| sad | 36 | 1 | 49 | 44 | 299 | 11 | 154 |
| surprise | 15 | 0 | 56 | 26 | 5 | 291 | 23 |
| neutral | 16 | 1 | 17 | 37 | 82 | 18 | 455 |

#### C6 efficientnet_lite0_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 187 | 0 | 46 | 8 | 17 | 3 | 12 |
| disgust | 12 | 3 | 2 | 0 | 1 | 0 | 0 |
| fear | 5 | 0 | 58 | 4 | 3 | 12 | 1 |
| happy | 16 | 0 | 21 | 789 | 17 | 21 | 29 |
| sad | 31 | 1 | 64 | 28 | 205 | 3 | 52 |
| surprise | 13 | 0 | 60 | 9 | 4 | 295 | 15 |
| neutral | 54 | 2 | 46 | 47 | 249 | 31 | 661 |

#### C7 mobilefacenet, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 49 | 15 | 3 | 86 | 80 | 61 | 197 |
| disgust | 1 | 6 | 0 | 18 | 16 | 4 | 10 |
| fear | 14 | 9 | 11 | 96 | 106 | 141 | 151 |
| happy | 3 | 2 | 2 | 666 | 73 | 33 | 100 |
| sad | 9 | 6 | 0 | 91 | 165 | 44 | 279 |
| surprise | 1 | 2 | 3 | 54 | 15 | 315 | 26 |
| neutral | 4 | 0 | 2 | 93 | 55 | 46 | 426 |

#### C7 mobilefacenet, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 47 | 14 | 7 | 57 | 43 | 37 | 68 |
| disgust | 2 | 4 | 0 | 2 | 3 | 1 | 6 |
| fear | 3 | 1 | 3 | 16 | 8 | 49 | 3 |
| happy | 0 | 1 | 2 | 703 | 73 | 31 | 83 |
| sad | 4 | 4 | 2 | 59 | 159 | 34 | 122 |
| surprise | 4 | 0 | 1 | 36 | 10 | 325 | 20 |
| neutral | 10 | 5 | 2 | 135 | 126 | 82 | 730 |

#### C7 mobilefacenet_int8, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 43 | 14 | 2 | 90 | 72 | 59 | 211 |
| disgust | 1 | 7 | 0 | 17 | 14 | 3 | 13 |
| fear | 12 | 8 | 9 | 96 | 95 | 134 | 174 |
| happy | 3 | 2 | 2 | 675 | 66 | 27 | 104 |
| sad | 6 | 6 | 0 | 100 | 141 | 40 | 301 |
| surprise | 0 | 1 | 3 | 60 | 15 | 300 | 37 |
| neutral | 5 | 1 | 1 | 94 | 51 | 35 | 439 |

#### C7 mobilefacenet_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 43 | 14 | 4 | 66 | 42 | 35 | 69 |
| disgust | 1 | 4 | 0 | 2 | 2 | 2 | 7 |
| fear | 3 | 1 | 2 | 18 | 10 | 46 | 3 |
| happy | 1 | 1 | 4 | 713 | 66 | 22 | 86 |
| sad | 2 | 4 | 1 | 60 | 148 | 29 | 140 |
| surprise | 3 | 0 | 0 | 36 | 9 | 318 | 30 |
| neutral | 9 | 5 | 1 | 139 | 99 | 68 | 769 |

#### C8 hsemotion_b0, FER2013: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 244 | 39 | 94 | 3 | 49 | 19 | 43 |
| disgust | 13 | 32 | 5 | 0 | 4 | 0 | 1 |
| fear | 72 | 12 | 219 | 9 | 113 | 34 | 69 |
| happy | 7 | 6 | 60 | 682 | 11 | 80 | 33 |
| sad | 79 | 6 | 69 | 15 | 280 | 10 | 135 |
| surprise | 7 | 0 | 223 | 14 | 1 | 167 | 4 |
| neutral | 63 | 4 | 39 | 46 | 90 | 51 | 333 |

#### C8 hsemotion_b0, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 167 | 20 | 64 | 2 | 4 | 4 | 12 |
| disgust | 1 | 14 | 2 | 0 | 1 | 0 | 0 |
| fear | 0 | 2 | 79 | 0 | 0 | 0 | 2 |
| happy | 7 | 5 | 54 | 708 | 10 | 90 | 19 |
| sad | 24 | 12 | 63 | 3 | 247 | 3 | 32 |
| surprise | 0 | 2 | 236 | 1 | 0 | 152 | 5 |
| neutral | 189 | 12 | 81 | 36 | 198 | 73 | 501 |

#### C8 hsemotion_b0, FER+ 8-class: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | neutral | happy | surprise | sad | angry | disgust | fear | contempt |
|---|---|---|---|---|---|---|---|---|
| neutral | 467 | 16 | 73 | 196 | 183 | 12 | 81 | 62 |
| happy | 18 | 682 | 90 | 10 | 7 | 4 | 54 | 28 |
| surprise | 5 | 1 | 152 | 0 | 0 | 2 | 236 | 0 |
| sad | 31 | 3 | 3 | 246 | 24 | 12 | 63 | 2 |
| angry | 12 | 2 | 4 | 4 | 167 | 20 | 64 | 0 |
| disgust | 0 | 0 | 0 | 1 | 1 | 14 | 2 | 0 |
| fear | 2 | 0 | 0 | 0 | 0 | 2 | 79 | 0 |
| contempt | 1 | 0 | 0 | 3 | 3 | 7 | 1 | 1 |

## 4. Face detectors

WIDER FACE validation (3,226 images): recall by face width in the pixels the detector read (n in brackets), and false positives per image.

| Detector | Detect size | Score threshold | <16 | 16-32 | 32-64 | 64-128 | 128+ | All faces | FP / image | int8 vs fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 yunet | 320 px | 0.9 | 0.1% (34406) | 17.7% (3248) | 58.2% (1078) | 72.3% (346) | 75.6% (45) | 3.8% | 0.001 | – |
| D1 yunet | 640 px | 0.9 | 0.1% (27062) | 19.9% (7344) | 53.6% (3248) | 66.8% (1078) | 78.5% (391) | 10.9% | 0.001 | – |
| D1 yunet_int8 | 320 px | 0.9 | 0.0% (34406) | 16.1% (3248) | 57.1% (1078) | 48.3% (346) | 0.0% (45) | 3.4% | 0.000 | -0.5 pp recall |
| D1 yunet_int8 | 640 px | 0.9 | 0.0% (27062) | 18.8% (7344) | 52.6% (3248) | 44.0% (1078) | 0.0% (391) | 9.1% | 0.001 | -1.8 pp recall |
| D1 yunet_int8 @ 0.5 (int8 score shift) | 320 px | 0.5 | 14.6% (34406) | 80.1% (3248) | 89.2% (1078) | 91.3% (346) | 91.1% (45) | 22.9% | 0.832 | +19.0 pp recall |
| D1 yunet_int8 @ 0.5 (int8 score shift) | 640 px | 0.5 | 26.0% (27062) | 80.5% (7344) | 89.4% (3248) | 91.2% (1078) | 92.8% (391) | 44.0% | 1.546 | +33.1 pp recall |
| D2 mediapipe | 320 px | 0.5 | 0.0% (34406) | 3.3% (3248) | 71.2% (1078) | 90.2% (346) | 97.8% (45) | 3.1% | 0.165 | – |
| D2 mediapipe | 640 px | 0.5 | 0.0% (27062) | 0.0% (7344) | 3.2% (3248) | 70.1% (1078) | 90.5% (391) | 3.1% | 0.158 | – |
| D3 ultraface | native | 0.7 | 18.0% (34142) | 76.9% (3257) | 85.1% (1200) | 92.0% (425) | 88.9% (99) | 25.9% | 0.483 | – |
| D4 retinaface | 320 px | 0.6 | 6.6% (34358) | 73.4% (3256) | 88.4% (1100) | 94.4% (358) | 100.0% (51) | 15.4% | 0.130 | – |
| D4 retinaface | 640 px | 0.6 | 10.9% (27038) | 73.4% (7346) | 88.1% (3251) | 93.0% (1087) | 97.3% (401) | 32.2% | 0.343 | – |
| D5 yoloface | native | 0.5 | 29.7% (27062) | 83.7% (7344) | 91.5% (3248) | 94.3% (1078) | 96.4% (391) | 47.4% | 0.155 | – |

Speed (frame 30 of the faces clip, 640×480) and memory, each model in a fresh process. Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Detector | Detect size | Threads | p50 ms | p95 ms | mean ms | n | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (anchored at 4 threads) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 yunet | 320 px | 1 | 8.51 | 14.52 | 9.88 | 506 | 64 | 68 | 77 | needs the Pi run | – | – |
| D1 yunet | 320 px | 2 | 7.95 | 16.27 | 9.70 | 517 | 65 | 69 | 78 | needs the Pi run | – | – |
| D1 yunet | 320 px | 4 | 8.82 | 11.45 | 8.67 | 577 | 64 | 69 | 78 | needs the Pi run | – | – |
| D1 yunet | 640 px | 1 | 32.90 | 50.74 | 36.29 | 200 | 65 | 69 | 95 | needs the Pi run | – | – |
| D1 yunet | 640 px | 2 | 36.24 | 53.45 | 38.30 | 200 | 64 | 69 | 95 | needs the Pi run | – | – |
| D1 yunet | 640 px | 4 | 31.32 | 40.54 | 30.73 | 200 | 64 | 69 | 95 | needs the Pi run | – | – |
| D1 yunet_int8 | 320 px | 1 | 21.09 | 35.22 | 24.16 | 207 | 64 | 69 | 75 | needs the Pi run | 0.40× vs yunet | – |
| D1 yunet_int8 | 320 px | 2 | 17.37 | 36.22 | 21.46 | 234 | 64 | 69 | 76 | needs the Pi run | 0.46× vs yunet | – |
| D1 yunet_int8 | 320 px | 4 | 25.08 | 62.21 | 31.51 | 200 | 64 | 69 | 76 | needs the Pi run | 0.35× vs yunet | other load 44% |
| D1 yunet_int8 | 640 px | 1 | 92.50 | 151.71 | 93.63 | 200 | 65 | 69 | 85 | needs the Pi run | 0.36× vs yunet | – |
| D1 yunet_int8 | 640 px | 2 | 93.72 | 125.10 | 95.65 | 200 | 64 | 69 | 84 | needs the Pi run | 0.39× vs yunet | – |
| D1 yunet_int8 | 640 px | 4 | 70.03 | 84.27 | 70.43 | 200 | 65 | 69 | 85 | needs the Pi run | 0.45× vs yunet | – |
| D2 mediapipe | 320 px | not settable | 5.63 | 6.78 | 5.44 | 919 | 64 | 124 | 130 | needs the Pi run | – | – |
| D2 mediapipe | 640 px | not settable | 5.82 | 7.87 | 5.68 | 881 | 65 | 125 | 133 | needs the Pi run | – | – |
| D3 ultraface | native | 1 | 16.54 | 28.16 | 18.70 | 268 | 65 | 75 | 89 | 23.3 (11.6–34.9) estimate | – | – |
| D3 ultraface | native | 2 | 21.43 | 27.25 | 20.98 | 239 | 64 | 76 | 90 | 30.2 (15.1–45.2) estimate | – | – |
| D3 ultraface | native | 4 | 19.43 | 25.12 | 18.99 | 264 | 64 | 76 | 90 | 27.3 (13.7–41.0) estimate | – | – |
| D4 retinaface | 320 px | 1 | 14.92 | 25.69 | 17.33 | 289 | 65 | 77 | 87 | 21.0 (10.5–31.5) estimate | – | – |
| D4 retinaface | 320 px | 2 | 13.68 | 26.02 | 16.95 | 295 | 65 | 78 | 88 | 19.2 (9.6–28.9) estimate | – | – |
| D4 retinaface | 320 px | 4 | 16.04 | 23.76 | 17.12 | 293 | 65 | 78 | 88 | 22.6 (11.3–33.9) estimate | – | – |
| D4 retinaface | 640 px | 1 | 63.58 | 89.51 | 64.70 | 200 | 64 | 77 | 112 | 89.5 (44.7–134.2) estimate | – | – |
| D4 retinaface | 640 px | 2 | 63.20 | 86.03 | 64.37 | 200 | 64 | 78 | 112 | 89.0 (44.5–133.4) estimate | – | – |
| D4 retinaface | 640 px | 4 | 56.94 | 69.90 | 55.65 | 200 | 65 | 78 | 113 | 80.1 (40.1–120.2) estimate | – | – |
| D5 yoloface | native | 1 | 179.91 | 232.47 | 183.29 | 200 | 65 | 87 | 150 | 253.2 (126.6–379.8) estimate | – | – |
| D5 yoloface | native | 2 | 200.94 | 231.03 | 194.19 | 200 | 65 | 88 | 151 | 282.8 (141.4–424.2) estimate | – | – |
| D5 yoloface | native | 4 | 148.54 | 175.11 | 149.57 | 200 | 64 | 88 | 152 | 209.1 (104.5–313.6) estimate | – | – |

| Detector | File MB | Parameters | Precision | Runtime | Landmarks | Trained on | Licence |
|---|---|---|---|---|---|---|---|
| D1 yunet | 0.23 | 53,121 | fp32 | opencv | True | WIDER FACE | MIT |
| D1 yunet_int8 | 0.10 | 53,359 | int8 | opencv | True | WIDER FACE | MIT |
| D2 mediapipe | 0.23 | – | fp16 | mediapipe | False | Google's own data, per its model card | Apache-2.0 |
| D3 ultraface | 1.27 | 281,135 | fp32 | ort | False | WIDER FACE | MIT |
| D4 retinaface | 1.74 | 423,264 | fp32 | ort | True | WIDER FACE | MIT |
| D5 yoloface | 12.25 | 3,047,872 | fp32 | ort | False | WIDER FACE | MIT file; Ultralytics' AGPL-3.0 claim |

## 5. Face width IRO sees

Computed, not measured: width = image width / (2 × tan(field of view / 2)) × 0.15 m / distance, the pixels a 15 cm wide face spans for an ideal (pinhole) lens with the face square to it, in IRO's 640×480 frame and at the 320-px detection size, for a 70° and a 110° horizontal field of view until IRO's lens is known. Read them against the WIDER bins above.

| Distance | 70° lens, 640 px wide | 70° lens, 320 px wide | 110° lens, 640 px wide | 110° lens, 320 px wide |
|---|---|---|---|---|
| 0.5 m | 137 | 69 | 67 | 34 |
| 1 m | 69 | 34 | 34 | 17 |
| 2 m | 34 | 17 | 17 | 8 |

## 6. Person detector

Demo recall: the demo frames in which a person was found. Every one contains a person, so it says nothing about false alarms.

| Model | COCO val2017 mAP50-95 | Demo recall | Trained on | Licence |
|---|---|---|---|---|
| P1 yolov8n_hailo_640 | – | 39/49 | COCO | AGPL-3.0 (Ultralytics) |
| P1 yolov8n_640 | 37.3 (published: Ultralytics README, COCO val2017, 640 px) | 39/49 | COCO | AGPL-3.0 (Ultralytics) |
| P1 yolov8n_320 | – | 36/49 | COCO | AGPL-3.0 (Ultralytics) |

Speed on frame 30 of the faces clip (the whole detect call, and session.run alone). Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Model | Threads | p50 ms | p95 ms | mean ms | n | session.run p50 ms | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (anchored at 4 threads) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 yolov8n_hailo_640 | 1 | 210.28 | 253.02 | 207.33 | 200 | 200.00 | 64 | 87 | 151 | 295.9 (148.0–443.9) estimate | – | – |
| P1 yolov8n_hailo_640 | 2 | 212.60 | 249.04 | 207.52 | 200 | 201.51 | 64 | 89 | 152 | 299.2 (149.6–448.8) estimate | – | – |
| P1 yolov8n_hailo_640 | 4 | 160.14 | 185.56 | 161.07 | 200 | 148.66 | 65 | 88 | 152 | 225.4 (112.7–338.1) estimate | – | – |
| P1 yolov8n_640 | 1 | 202.89 | 251.66 | 203.46 | 200 | 193.70 | 65 | 87 | 151 | 285.5 (142.8–428.3) estimate | – | – |
| P1 yolov8n_640 | 2 | 204.71 | 243.58 | 202.22 | 200 | 193.10 | 64 | 88 | 152 | 288.1 (144.1–432.2) estimate | – | – |
| P1 yolov8n_640 | 4 | 156.95 | 184.33 | 157.68 | 200 | 145.57 | 64 | 88 | 152 | 220.9 (110.4–331.3) estimate | – | – |
| P1 yolov8n_320 | 1 | 48.48 | 69.65 | 50.02 | 200 | 45.23 | 65 | 87 | 105 | 68.2 (34.1–102.3) estimate | – | – |
| P1 yolov8n_320 | 2 | 53.47 | 67.97 | 51.16 | 200 | 50.33 | 64 | 88 | 106 | 75.3 (37.6–112.9) estimate | – | – |
| P1 yolov8n_320 | 4 | 45.55 | 56.35 | 44.79 | 200 | 41.97 | 65 | 89 | 107 | 64.1 (32.1–96.2) estimate | – | – |

## 7. End to end

IRO's camera-service settings (iro-autonomy/systemd/iro-perception.service): 640×480 at 30 fps, faces detected at 320 px on the long side (and at 640 px for comparison; UltraFace and YOLO-face take a fixed input, so they run once, at their native size), 2 OpenCV threads, emotions classified 8 times a second, and the dashboard stream JPEG-encoded 10 times a second at 800 px at most. Clips are decoded as fast as the pipeline runs. The runs share the benchmark's process, so their memory is not shown here: the per-model figures above come from fresh processes.

| Config | Clip | Detect max side | Person check | Frames | ms / frame | fps | CPU % (100 = one core) | Detector p50 ms | Emotion p50 ms | Person p50 ms | Check cost ms / frame | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | eldercare_640x480 | 320 px | – | 1982 | 15.39 | 65.0 | 190 | 15.21 | – | – | – | – |
| emotion | eldercare_640x480 | 320 px | yolov8n_320 every 0.5 s | 1982 | 18.98 | 52.7 | 186 | 14.40 | – | 59.73 | +3.59 | – |
| emotion | eldercare_640x480 | 640 px | – | 1982 | 42.98 | 23.3 | 185 | 43.60 | – | – | – | – |
| emotion | eldercare_640x480 | 640 px | yolov8n_320 every 0.5 s | 1982 | 46.30 | 21.6 | 184 | 43.32 | – | 57.37 | +3.32 | – |
| emotion | faces_640x480 | 320 px | – | 435 | 21.58 | 46.3 | 174 | 14.08 | 4.94 | – | – | – |
| emotion | faces_640x480 | 320 px | yolov8n_320 every 0.5 s | 435 | 28.96 | 34.5 | 174 | 14.65 | 4.94 | 58.84 | +7.38 | – |
| emotion | faces_640x480 | 640 px | – | 435 | 50.51 | 19.8 | 181 | 45.38 | 4.87 | – | – | – |
| emotion | faces_640x480 | 640 px | yolov8n_320 every 0.5 s | 435 | 56.64 | 17.7 | 182 | 44.05 | 4.73 | 57.93 | +6.13 | – |
| emotion_fer | eldercare_640x480 | 320 px | – | 1982 | 6.93 | 144.4 | 124 | 5.56 | – | – | – | – |
| emotion_fer | eldercare_640x480 | 320 px | yolov8n_320 every 0.5 s | 1982 | 10.71 | 93.3 | 140 | 5.44 | – | 58.28 | +3.78 | – |
| emotion_fer | eldercare_640x480 | 640 px | – | 1982 | 6.17 | 162.1 | 133 | 5.54 | 4.46 | – | – | – |
| emotion_fer | eldercare_640x480 | 640 px | yolov8n_320 every 0.5 s | 1982 | 10.47 | 95.5 | 146 | 5.80 | 4.39 | 56.07 | +4.30 | – |
| emotion_fer | faces_640x480 | 320 px | – | 435 | 13.80 | 72.5 | 134 | 5.87 | 3.65 | – | – | – |
| emotion_fer | faces_640x480 | 320 px | yolov8n_320 every 0.5 s | 435 | 19.07 | 52.4 | 148 | 5.68 | 3.62 | 53.14 | +5.27 | – |
| emotion_fer | faces_640x480 | 640 px | – | 435 | 11.96 | 83.6 | 127 | 5.73 | 3.55 | – | – | – |
| emotion_fer | faces_640x480 | 640 px | yolov8n_320 every 0.5 s | 435 | 20.03 | 49.9 | 150 | 5.91 | 3.62 | 62.53 | +8.07 | – |
| retinaface_efficientnet_lite0 | eldercare_640x480 | 320 px | – | 1982 | 22.98 | 43.5 | 149 | 23.53 | – | – | – | – |
| retinaface_efficientnet_lite0 | eldercare_640x480 | 640 px | – | 1982 | 71.35 | 14.0 | 150 | 72.17 | – | – | – | – |
| retinaface_efficientnet_lite0 | faces_640x480 | 320 px | – | 435 | 36.28 | 27.6 | 138 | 24.21 | 11.41 | – | – | – |
| retinaface_efficientnet_lite0 | faces_640x480 | 640 px | – | 435 | 82.12 | 12.2 | 148 | 74.06 | 10.66 | – | – | – |
| retinaface_hsemotion | eldercare_640x480 | 320 px | – | 1982 | 24.71 | 40.5 | 144 | 23.82 | – | – | – | – |
| retinaface_hsemotion | eldercare_640x480 | 640 px | – | 1982 | 70.51 | 14.2 | 151 | 73.95 | – | – | – | – |
| retinaface_hsemotion | faces_640x480 | 320 px | – | 435 | 57.62 | 17.4 | 124 | 24.48 | 41.83 | – | – | – |
| retinaface_hsemotion | faces_640x480 | 640 px | – | 435 | 106.88 | 9.4 | 136 | 72.30 | 39.72 | – | – | – |
| ultraface_mini_xception | eldercare_640x480 | native | – | 1982 | 23.39 | 42.8 | 163 | 24.17 | – | – | – | – |
| ultraface_mini_xception | faces_640x480 | native | – | 435 | 25.79 | 38.8 | 154 | 23.71 | 1.90 | – | – | – |
| yoloface_mobilenetv3_small | eldercare_640x480 | native | – | 1982 | 192.49 | 5.2 | 181 | 199.65 | – | – | – | – |
| yoloface_mobilenetv3_small | faces_640x480 | native | – | 435 | 194.62 | 5.1 | 180 | 193.19 | 3.52 | – | – | – |
| yunet_mobilefacenet | eldercare_640x480 | 320 px | – | 1982 | 15.36 | 65.1 | 192 | 14.32 | – | – | – | – |
| yunet_mobilefacenet | eldercare_640x480 | 640 px | – | 1982 | 42.93 | 23.3 | 186 | 43.68 | – | – | – | – |
| yunet_mobilefacenet | faces_640x480 | 320 px | – | 435 | 40.21 | 24.9 | 133 | 14.36 | 39.90 | – | – | – |
| yunet_mobilefacenet | faces_640x480 | 640 px | – | 435 | 69.35 | 14.4 | 152 | 44.60 | 40.86 | – | – | – |

## 8. How the Pi estimates were made

- Anchor: Ultralytics' published Pi 5 time for YOLOv8n on ONNX Runtime, fp32, 640 px: 198.69 ms.
- This machine: yolov8n_640 at 4 threads, session.run alone, with ONNX Runtime's default settings (spinning on) as Ultralytics ran it: p50 141.18 ms.
- For comparison, not used for the factor: yolov8n_640 through OrtDetector (spinning off, as the person check runs beside the pipeline), session.run p50 145.57 ms at 4 threads.
- Factor: 198.69 / 141.18 = 1.41. Every fp32 ONNX Runtime p50 is multiplied by it at every thread count (anchored at 4 threads), given a ±50% band and labelled "estimate".
- The factor scales whole calls (preprocessing, session.run and decoding), while the anchor is session.run alone.
- int8, OpenCV (YuNet) and MediaPipe (BlazeFace) cells say "needs the Pi run": laptop-to-Pi ratios for such runtimes range from 0.6× to 5.7× in published comparisons (collected in the Pi research note, docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-pi5.md, not measured here), too wide to scale.

## 9. What waits for the Pi run and for a colour test set

- **The Pi run** (the same command on IRO's Pi 5): the YuNet and BlazeFace speeds and every int8 speed. Measured here but not scaled: C3 mini_xception_int8, C4 ferplus_vgg13_int8, C5 mobilenetv3_small_int8, C6 efficientnet_lite0_int8, C7 mobilefacenet_int8, D1 yunet, D1 yunet_int8, D2 mediapipe.
- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are not ruled out: colour models scored on a grey test set. Any choice involving them stays provisional until a labelled colour set (for example a recording on IRO's camera) is added through the same command.
- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same command reruns with the real ones.
