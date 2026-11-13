# IRO vision benchmark

Every number was measured on the machine described under Conditions, except figures marked "published" (taken from their sources), Pi 5 figures marked "estimate", and the face widths in section 5, which are computed from a formula.

## 1. Conditions

- **prepare** not run
- **accuracy** not run
- **speed** not run
- **detectors** 2026-11-13 10:11:28, 534 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 82%, plan Balanced; CPU load 24.2% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **person** not run
- **e2e** not run
- **report** 2026-11-13 10:20:23: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 88%, plan Balanced; CPU load 10.0% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors

Every timed loop (each speed row, each end-to-end run) records the power, the CPU frequency and the CPU use around itself, its own process's and the whole machine's; its Flag column says "battery" when it ran on battery and "other load N%" when other processes used 25% of the machine or more. On a Pi each loop also records the real ARM clock before and after it (`vcgencmd measure_clock arm`, arm_mhz in vision_results.json) and `vcgencmd get_throttled` before and after it. The Flag column says "throttled 0x…" when the firmware reported under-voltage, a capped clock, throttling or its soft temperature limit at the end of the loop, and "throttled during 0x…" when such an episode began and ended inside it (a since-boot bit that was clear before the loop). A since-boot bit already set before a loop cannot show a repeat inside it. Rerun flagged rows on AC power (on a Pi: its own supply, cooled) on a quiet machine.

## 2. Emotion classifiers

Accuracy: not run (the accuracy phase)

Speed and memory: not run (the speed phase)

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

WIDER FACE validation (3,226 images): recall by face width in the pixels the detector read (n in brackets), and false positives per image.

| Detector | Detect size | Score threshold | <16 | 16-32 | 32-64 | 64-128 | 128+ | All faces | FP / image | int8 vs fp32 |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 yunet @ 0.7 | 320 px | 0.7 | 9.6% (34406) | 74.4% (3248) | 86.5% (1078) | 90.5% (346) | 91.1% (45) | 17.9% | 0.140 | – |
| D1 yunet @ 0.7 | 640 px | 0.7 | 15.9% (27062) | 74.3% (7344) | 85.6% (3248) | 88.3% (1078) | 91.0% (391) | 35.4% | 0.301 | – |
| D4 retinaface @ 0.7 | 320 px | 0.7 | 5.3% (34358) | 70.1% (3256) | 87.6% (1100) | 93.9% (358) | 100.0% (51) | 14.0% | 0.075 | – |
| D4 retinaface @ 0.7 | 640 px | 0.7 | 8.8% (27038) | 69.8% (7346) | 87.1% (3251) | 91.7% (1087) | 97.3% (401) | 30.0% | 0.198 | – |

Recall by WIDER attribute, over the faces the pipeline would keep: at least 34 px (min_face_px) in IRO's 640×480 frame, which is the Min face px column in the pixels each detector read (n in brackets). Clean: sharp or normally blurred, normal light, nothing covering the face, a typical pose. Turned: an atypical pose.

| Detector | Detect size | Score threshold | Min face px | All kept | Clean | Turned | Partly hidden | Heavily hidden | Extreme light | Heavy blur | Exaggerated expression |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 yunet @ 0.7 | 320 px | 0.7 | 17 | 79.8% (4265) | 93.3% (3042) | 27.5% (397) | 57.0% (302) | 28.4% (356) | 74.9% (255) | 32.4% (105) | 76.3% (173) |
| D1 yunet @ 0.7 | 640 px | 0.7 | 34 | 87.3% (4265) | 97.6% (3042) | 40.8% (397) | 74.8% (302) | 44.9% (356) | 85.9% (255) | 46.7% (105) | 89.0% (173) |
| D4 retinaface @ 0.7 | 320 px | 0.7 | 17 | 78.3% (4319) | 90.9% (3081) | 31.8% (402) | 52.5% (303) | 28.6% (360) | 73.8% (260) | 38.0% (108) | 74.3% (175) |
| D4 retinaface @ 0.7 | 640 px | 0.7 | 34 | 89.5% (4298) | 98.0% (3066) | 59.6% (401) | 76.8% (302) | 49.0% (359) | 88.7% (257) | 48.6% (107) | 89.7% (174) |

Speed and memory: not run (the speed phase)

| Detector | File MB | Parameters | Precision | Runtime | Landmarks | Trained on | Licence |
|---|---|---|---|---|---|---|---|
| D1 yunet | – | – | fp32 | opencv | True | WIDER FACE | MIT |
| D4 retinaface | – | – | fp32 | ort | True | WIDER FACE | MIT |

## 5. Face width IRO sees

Computed, not measured: width = image width / (2 × tan(field of view / 2)) × 0.15 m / distance, the pixels a 15 cm wide face spans for an ideal (pinhole) lens with the face square to it, in IRO's 640×480 frame and at the 320-px detection size, for a 70° and a 110° horizontal field of view until IRO's lens is known. Read them against the WIDER bins above.

| Distance | 70° lens, 640 px wide | 70° lens, 320 px wide | 110° lens, 640 px wide | 110° lens, 320 px wide |
|---|---|---|---|---|
| 0.5 m | 137 | 69 | 67 | 34 |
| 1 m | 69 | 34 | 34 | 17 |
| 2 m | 34 | 17 | 17 | 8 |

## 6. Person detector

not run (the person phase)

## 7. End to end

not run (the e2e phase)

## 8. How the Pi estimates were made

not run: the speed phase has not timed yolov8n_640 at 4 threads

## 9. What waits for the Pi run and for a colour test set

- **The Pi run** (the same command on IRO's Pi 5): the YuNet and BlazeFace speeds and every int8 speed. Measured here but not scaled: not run (the speed phase).
- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are not ruled out: colour models scored on a grey test set. Any choice involving them stays provisional until a labelled colour set (for example a recording on IRO's camera) is added through the same command.
- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same command reruns with the real ones.
