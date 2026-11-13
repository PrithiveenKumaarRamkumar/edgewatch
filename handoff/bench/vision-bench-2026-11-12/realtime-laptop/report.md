# IRO vision benchmark

Every number was measured on the machine described under Conditions, except figures marked "published" (taken from their sources), Pi 5 figures marked "estimate", and the face widths in section 5, which are computed from a formula.

## 1. Conditions

- **prepare** not run
- **accuracy** not run
- **speed** not run
- **detectors** not run
- **person** not run
- **e2e** 2026-11-13 10:21:36, 326 s: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 89%, plan Balanced; CPU load 17.9% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors
- **report** 2026-11-13 10:27:03: ITSLOAN20410357 (Windows-11-10.0.26200-SP0, AMD64), Intel(R) Core(TM) i7-1065G7 CPU @ 1.30GHz, 4 cores / 8 logical, 16.7 GB RAM; power AC, battery 92%, plan Balanced; CPU load 11.7% before the phase; python 3.14.10, numpy 2.5.4, onnxruntime 1.31.1, opencv 5.0.0, mediapipe 1.2.2; no Pi sensors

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

WIDER FACE: not run (the detectors phase)

Speed and memory: not run (the speed phase)

## 5. Face width IRO sees

not run (the detectors phase)

## 6. Person detector

not run (the person phase)

## 7. End to end


Real time, as IRO's camera delivers frames: each clip played at 30 fps, IRO's camera rate, whatever its own rate (a 15-fps clip plays at twice its speed), with the same settings, and a frame the pipeline is too late for skipped, as from a live camera. CPU % is the pipeline's process over the clip (100 = one core); CPU ms per camera frame spreads that CPU time over every frame of the clip, read or skipped. It includes decoding the file, skipped frames too, and leaves out the dashboard's HTTP API, which the benchmark does not start. The thread count is OpenCV's (YuNet) and the ONNX Runtime face detector's (RetinaFace); MediaPipe keeps its own threads, and the emotion model its 1. The person check, where a row has one, runs in the pipeline's own thread, as in the throughput rows, so a frame it delays is skipped; in a thread of its own, as proposed for IRO, the pipeline would read some of those frames and use a little more CPU than shown. Compare its skipped frames with the row above it.

| Config | Clip | Detect max side | OpenCV threads | min_face_px | Person check | Frames read | Frames skipped | CPU % (100 = one core) | CPU ms per camera frame | Detector p50 ms | Emotion p50 ms | Person p50 ms | Flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| retinaface07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | – | 1982 | 0 | 81 | 27.12 | 24.74 | – | – | – |
| retinaface07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 1893 | 89 | 87 | 29.03 | 25.92 | – | 65.37 | – |
| retinaface07_ferplus | faces_640x480 | 320 px | 1 | 34 | – | 434 | 1 | 90 | 29.99 | 24.87 | 3.35 | – | – |
| retinaface07_ferplus | faces_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 409 | 26 | 95 | 31.65 | 24.44 | 3.46 | 62.06 | – |
| yunet07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | – | 1982 | 0 | 54 | 17.97 | 14.95 | – | – | – |
| yunet07_ferplus | eldercare_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 1915 | 67 | 70 | 23.27 | 15.24 | – | 67.62 | – |
| yunet07_ferplus | faces_640x480 | 320 px | 1 | 34 | – | 435 | 0 | 70 | 23.31 | 14.96 | 3.71 | – | – |
| yunet07_ferplus | faces_640x480 | 320 px | 1 | 34 | yolov8n_320 every 0.5 s, 1 thread | 420 | 15 | 80 | 26.62 | 15.64 | 3.62 | 58.23 | – |

## 8. How the Pi estimates were made

not run: the speed phase has not timed yolov8n_640 at 4 threads

## 9. What waits for the Pi run and for a colour test set

- **The Pi run** (the same command on IRO's Pi 5): the YuNet and BlazeFace speeds and every int8 speed. Measured here but not scaled: not run (the speed phase).
- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are not ruled out: colour models scored on a grey test set. Any choice involving them stays provisional until a labelled colour set (for example a recording on IRO's camera) is added through the same command.
- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same command reruns with the real ones.
