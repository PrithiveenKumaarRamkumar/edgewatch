# IRO vision benchmark

Every number was measured on the machine described under Conditions, except figures marked "published" (taken from their sources), Pi 5 figures marked "estimate", and the face widths in section 5, which are computed from a formula.

## 1. Conditions

- **prepare** not run
- **accuracy** 2026-11-13 00:20:23, 17 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 44%, plan Balanced; CPU load 20.8% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **speed** 2026-11-13 00:20:42, 53 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 44%, plan Balanced; CPU load 22.4% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **detectors** not run
- **person** not run
- **e2e** not run
- **report** 2026-11-13 00:21:36, 0 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 45%, plan Balanced; CPU load 9.7% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors

Every timed loop (each speed row, each end-to-end run) records the power, the CPU frequency and the CPU use around itself, its own process's and the whole machine's; its Flag column says "battery" when it ran on battery and "other load N%" when other processes used 25% of the machine or more. On a Pi each loop also records the real ARM clock before and after it (`vcgencmd measure_clock arm`, arm_mhz in vision_results.json) and `vcgencmd get_throttled` before and after it. The Flag column says "throttled 0x…" when the firmware reported under-voltage, a capped clock, throttling or its soft temperature limit at the end of the loop, and "throttled during 0x…" when such an episode began and ended inside it (a since-boot bit that was clear before the loop). A since-boot bit already set before a loop cannot show a repeat inside it. Rerun flagged rows on AC power (on a Pi: its own supply, cooled) on a quiet machine.

## 2. Emotion classifiers

FER2013 PrivateTest (3,589 faces, the original 7 labels) and the FER+ majority labels of the same rows (3,137 faces without contempt, 7 classes, for every model).

| Model | FER2013 macro-F1 rank | FER+ macro-F1 rank | FER2013 accuracy | FER2013 macro-F1 | FER+ accuracy | FER+ macro-F1 | FER+ faces | FER+ 8-class accuracy | FER+ 8-class macro-F1 | int8 vs fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| C5 mobilenetv3_small | 1 | 1 | 67.3% | 0.661 | 68.5% | 0.602 | 3137 | – | – | – |
| C5 mobilenetv3_small_int8 | 2 | 2 | 64.6% | 0.631 | 65.3% | 0.588 | 3137 | – | – | FER2013 -2.7 pp, FER+ -3.2 pp |

Ranks are by macro-F1 within each label set; there is no combined rank. Each label set favours the models trained on it: FER+ the FER+-trained C2 and C4, FER2013 the FER2013-trained C1, C3, C5 and C6. FER+ scores every model on one common basis: the 3,137 rows FER+ kept that are not contempt, over 7 classes (an 8-class model's contempt column is dropped and each row renormalised), so 7- and 8-class models are ranked on the same rows and classes.

Score quality (Laya reads the whole score list; IRO's decider acts on an emotion a face has held for 1 s at a confidence of 0.5 or more, and its reflexes need 0.55, per iro-autonomy/configs/iro.toml):

| Model | FER2013 mean top p | FER2013 norm. entropy | FER2013 ECE | FER+ mean top p | FER+ norm. entropy | FER+ ECE |
|---|---|---|---|---|---|---|
| C5 mobilenetv3_small | 0.686 | 0.482 | 0.030 | 0.700 | 0.467 | 0.035 |
| C5 mobilenetv3_small_int8 | 0.661 | 0.510 | 0.028 | 0.674 | 0.496 | 0.032 |

- Normalised entropy: each face's entropy over the classes divided by ln(classes), averaged: 0 puts all the probability on one class, 1 spreads it evenly.
- ECE (expected calibration error): the faces binned by top probability into 15 equal-width bins; the gap between each bin's accuracy and its mean top probability, weighted by its share of the faces: 0 means a 70% answer is right 70% of the time.

Speed (batch 1: one face crop from the faces clip, resized by each model) and memory, each model in a fresh process. Timing per model and thread count: 20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most; n is the number of timed calls.

| Model | Threads | p50 ms | p95 ms | mean ms | n | RSS after imports MB | RSS after load MB | Process peak RSS MB (lifetime, incl. loading) | Pi 5 p50 ms (anchored at 4 threads) | int8 speed-up | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C5 mobilenetv3_small | 1 | 1.51 | 3.96 | 2.02 | 2476 | 64 | 80 | 83 | 4.3 (2.2–6.5) estimate | – | – |
| C5 mobilenetv3_small | 2 | 1.58 | 5.40 | 2.38 | 2100 | 64 | 80 | 83 | 4.5 (2.3–6.8) estimate | – | – |
| C5 mobilenetv3_small | 4 | 1.95 | 3.89 | 2.15 | 2326 | 64 | 80 | 83 | 5.6 (2.8–8.4) estimate | – | – |
| C5 mobilenetv3_small_int8 | 1 | 4.70 | 10.99 | 5.96 | 838 | 64 | 78 | 83 | needs the Pi run | 0.32× vs mobilenetv3_small | – |
| C5 mobilenetv3_small_int8 | 2 | 3.52 | 11.76 | 5.54 | 903 | 64 | 79 | 84 | needs the Pi run | 0.45× vs mobilenetv3_small | – |
| C5 mobilenetv3_small_int8 | 4 | 3.61 | 10.20 | 4.85 | 1030 | 65 | 79 | 84 | needs the Pi run | 0.54× vs mobilenetv3_small | – |

| Model | File MB | Parameters | Precision | Runtime | Trained on | Licence |
|---|---|---|---|---|---|---|
| C5 mobilenetv3_small | 6.11 | 1,518,975 | fp32 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| C5 mobilenetv3_small_int8 | 1.87 | 1,558,993 | int8 | ort | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |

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
| C5 mobilenetv3_small | 55.6% | 58.2% | 45.5% | 86.9% | 57.4% | 74.8% | 72.4% |
| C5 mobilenetv3_small_int8 | 57.0% | 49.1% | 42.2% | 83.0% | 59.6% | 72.6% | 64.2% |

Recall per class, FER+ majority labels, the common 7-class basis (rows without contempt; an 8-class model's contempt column dropped):

| Model | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| C5 mobilenetv3_small | 75.5% | 55.6% | 69.9% | 87.1% | 57.3% | 76.3% | 52.7% |
| C5 mobilenetv3_small_int8 | 76.9% | 55.6% | 66.3% | 84.0% | 56.5% | 75.0% | 46.8% |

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
| angry | 280 | 1 | 45 | 12 | 93 | 11 | 49 |
| disgust | 15 | 27 | 7 | 0 | 3 | 2 | 1 |
| fear | 71 | 0 | 223 | 16 | 114 | 53 | 51 |
| happy | 17 | 0 | 25 | 730 | 38 | 21 | 48 |
| sad | 49 | 0 | 67 | 14 | 354 | 8 | 102 |
| surprise | 19 | 0 | 51 | 20 | 11 | 302 | 13 |
| neutral | 37 | 2 | 37 | 24 | 113 | 11 | 402 |

#### C5 mobilenetv3_small_int8, FER+: confusion matrix (rows: true label, columns: predicted)

| true \ predicted | angry | disgust | fear | happy | sad | surprise | neutral |
|---|---|---|---|---|---|---|---|
| angry | 210 | 1 | 37 | 4 | 14 | 3 | 4 |
| disgust | 4 | 10 | 3 | 0 | 1 | 0 | 0 |
| fear | 7 | 1 | 55 | 3 | 4 | 11 | 2 |
| happy | 23 | 0 | 24 | 750 | 27 | 26 | 43 |
| sad | 36 | 7 | 89 | 8 | 217 | 5 | 22 |
| surprise | 15 | 0 | 61 | 4 | 6 | 297 | 13 |
| neutral | 96 | 1 | 90 | 20 | 344 | 29 | 510 |

## 4. Face detectors

WIDER FACE: not run (the detectors phase)

Speed and memory: not run (the speed phase)

## 5. Face width IRO sees

not run (the detectors phase)

## 6. Person detector

not run (the person phase)

## 7. End to end

not run (the e2e phase)

## 8. How the Pi estimates were made

- Anchor: Ultralytics' published Pi 5 time for YOLOv8n on ONNX Runtime, fp32, 640 px: 198.69 ms.
- This machine: yolov8n_640 at 4 threads, session.run alone, with ONNX Runtime's default settings (spinning on) as Ultralytics ran it: p50 69.24 ms.
- Factor: 198.69 / 69.24 = 2.87. Every fp32 ONNX Runtime p50 is multiplied by it at every thread count (anchored at 4 threads), given a ±50% band and labelled "estimate".
- The factor scales whole calls (preprocessing, session.run and decoding), while the anchor is session.run alone.
- int8, OpenCV (YuNet) and MediaPipe (BlazeFace) cells say "needs the Pi run": laptop-to-Pi ratios for such runtimes range from 0.6× to 5.7× in published comparisons (collected in the Pi research note, docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-pi5.md, not measured here), too wide to scale.

## 9. What waits for the Pi run and for a colour test set

- **The Pi run** (the same command on IRO's Pi 5): the YuNet and BlazeFace speeds and every int8 speed. Measured here but not scaled: C5 mobilenetv3_small_int8.
- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are not ruled out: colour models scored on a grey test set. Any choice involving them stays provisional until a labelled colour set (for example a recording on IRO's camera) is added through the same command.
- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same command reruns with the real ones.
