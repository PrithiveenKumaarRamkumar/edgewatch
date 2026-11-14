# IRO vision benchmark: results and recommendation

Status: measured on 2026-11-12 on the second laptop, then argued against by a fresh reviewer, whose numbers were
rerun before they went in here. **On 2026-11-13 it ran on IRO's own Pi 5**, thermally throttled throughout
(section 2, "On IRO's Pi 5"). **The user agreed the recommendation on 2026-11-13** (section 7), choosing
`camera.fps=15` for the frame rate, **except for the emotion model**: on 2026-11-14 they confirmed keeping both
FER-Plus and deepface, switchable as today, rather than retiring deepface. The next branch (`iro-companion`, IRO as
a companion) adopts it.

Design: `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`. The generated report, raw results and
every extra check are in `handoff/bench/vision-bench-2026-11-12/` (section 8 lists the files).

## 1. Conditions

- **Machine:** Surface Laptop 3, Intel i7-1065G7 (4 cores / 8 threads, 15 W class), 16.7 GB RAM, Windows 11.
  It was on AC with the Balanced plan and the default power mode.
- **Software:** Python 3.14.10, ONNX Runtime 1.31.1, OpenCV 5.0.0 (`opencv-python-headless` 5.0.0.93),
  MediaPipe 1.2.2, NumPy 2.5.4.
- **Main run:** `python -m edgewatch bench vision --bench configs/bench_vision.yaml`, 15:34–17:02, exit 0, no
  phase errors.
  - CPU load from other programs before each phase was 12–33%.
  - Two speed rows are flagged for other load ≥ 25% of the machine: C7 int8 at 2 threads and YuNet int8 at
    320 px, 4 threads. Neither model is in contention, so they were not rerun.
- **Extra runs:**
  - YuNet fp32 at score thresholds 0.5, 0.6 and 0.7 (detectors phase only), 17:21–17:32.
  - The checks in sections 2–3 (scripts in `checks/`), all on AC with 7–14% other load.
- **Fine-tuned here:**
  - **C5 MobileNetV3-Small:** 9 epochs in 76 min, best PublicTest 66.2%.
  - **C6 EfficientNet-Lite0:** 3 epochs in 91 min, best PublicTest 61.7%. It got only 3 epochs: 28.7 min
    per epoch against the design's ~3 h CPU cap for the two models.
  - **The float check:** before quantizing, `python -m edgewatch.emotion.quantize` scores each through the
    benchmark's own preprocessing. Both matched their training accuracy, 0.23 and 0.64 points apart (limit 1).

**The laptop's sustained clock (read this before any Pi estimate).** This laptop runs multi-core work at full
turbo for about 20 s, then drops to its sustained power limit. YOLOv8n at 640 px on 4 threads took 64–71 ms per
call for the first 20 s of a continuous run, then settled near 132 ms. On one thread it barely changes: 184 ms
in a short burst, 194 ms sustained.

- The benchmark times models back to back, so every row is in the sustained state. That is IRO's state too,
  since IRO runs continuously.
- The same thing makes threads scale poorly here. YOLOv8n's session.run takes 193.7 ms on 1 thread, 193.1 on 2
  and 145.6 on 4 (141.2 with ORT's default spinning).
- **What it means for the Pi estimates:**
  - The factor (Pi 5 published 198.69 ms ÷ 141.18 ms = **1.41**) is self-consistent at 4 threads.
  - A Pi 5 has no turbo and should scale closer to linearly, so the lower thread counts are probably
    optimistic: **2-thread estimates by about 1.3×** (inside the ±50% band) and **1-thread estimates by
    about 2×**. These were assumptions until the Pi run.
  - **IRO then measured** 1.40× the estimates at 1 thread, 0.96× at 2 and 0.84× at 4 (medians over 15 rows
    each), while throttled (section 2, "On IRO's Pi 5"). So the 1-thread estimates were optimistic by about
    1.4×, and the others were about right.
  - Tiny models are dominated by per-call overhead, which follows single-core speed. The laptop is 1.8–2.2×
    faster single-core than a Pi 5 (research note).
  - Read the 1-thread Pi estimates as lower bounds.
- The factor sits just below the plan's expected 1.5–4 for this reason: it is a laptop effect, not a fault in
  the anchor.

## 2. Results

### Face detectors

WIDER FACE validation (3,226 images). The bins are face widths in the pixels the detector read, at 320 px unless
stated. Laptop times are p50 at 1 thread. The Pi column was estimated with a ±50% band before the Pi run; where it
says "IRO", it is IRO's measured p50 at 1 thread, throttled (section 2, "On IRO's Pi 5").

| Detector | Threshold | 16–32 px | 32–64 px | 64–128 px | 128+ px | False positives / image | Laptop ms | Pi 5 ms |
|---|---|---|---|---|---|---|---|---|
| YuNet (edgewatch's default) | 0.9 | 17.7% | 58.2% | 72.3% | 75.6% | 0.001 | 8.5 | IRO: 13.95 (Pi 4B, published: 33 ms at 320×240, 4 threads) |
| **YuNet** | **0.7** | **74.4%** | **86.5%** | **90.5%** | **91.1%** | **0.140** | **8.5 (timed at 0.9)** | **IRO: 13.95 (timed at 0.9)** |
| YuNet | 0.6 | 78.4% | 88.5% | 90.5% | 91.1% | 0.399 | 8.5 (timed at 0.9) | IRO: 13.95 (timed at 0.9) |
| YuNet | 0.5 | 80.6% | 89.6% | 91.3% | 93.3% | 0.820 | 8.5 (timed at 0.9) | IRO: 13.95 (timed at 0.9) |
| RetinaFace mv1_0.25 | 0.6 | 73.4% | 88.4% | 94.4% | 100% | 0.130 | 14.9 | 21.0 (10.5–31.5); IRO: 27.55 |
| UltraFace RFB-320 (native 320×240) | 0.7 | 76.9% | 85.1% | 92.0% | 88.9% | 0.483 | 16.5 | 23.3 (11.6–34.9); IRO: 17.60 |
| YOLOv8n-face (native 640) | 0.5 | 83.7% | 91.5% | 94.3% | 96.4% | 0.155 | 179.9 | 253 (127–380); IRO: 441.8 |
| MediaPipe BlazeFace short range | 0.5 | see below | | | | 0.165 | 5.6 | IRO: 5.34 (its own threads) |

- **MediaPipe shrinks every frame to 128 px itself**, so what matters is a face's size in IRO's 640-px frame.
  There it finds 0% of 16–32 px faces, 3.2% of 32–64 px, 70.1% of 64–128 px and 90.5% of 128+ px faces.
  - Its box shape costs it a little under the IoU 0.5 matching. The review found 76.7% at 64–128 px with IoU
    0.3, but still at most 4.5% at 40–48 px.
  - It needs a face about 64 px wide, which is about 1 m with a 70° lens.
- **At 640 px and 0.7, YuNet** recalls 74.3 / 85.6 / 88.3 / 91.0% (0.301 false positives per image, 32.9 ms).
  **RetinaFace at 640 px** recalls 73.4 / 88.1 / 93.0 / 97.3% (0.343, 63.6 ms).
- **The YuNet threshold runs scored WIDER only.** Timed separately on IRO's speed frame, YuNet at 0.7 took
  8.5–12 ms per call, depending on the laptop's clock state (section 1). That is in line with 0.9: the
  threshold only changes how many boxes reach NMS.

**At the sizes the pipeline keeps.** The pipeline drops any face under `emotion.min_face_px` (40 frame px today,
which is 20 px at 320) before tracking (`pipeline.py:141`). So false positives below that size cost nothing.

- Of YuNet 0.7's false positives, 84% are smaller than that.
- **Counting only boxes of 20 px or more at 320:**

  | Detector | False positives / image (≥ 20 px) | Recall, faces ≥ 20 px | Clean faces | Turned (atypical pose) | Partial occlusion | Extreme light | Heavy blur |
  |---|---|---|---|---|---|---|---|
  | YuNet 0.9 | 0.001 | – | 53% (review) | – | – | – | – |
  | YuNet 0.6 | 0.044 | – | – | – | – | – | – |
  | **YuNet 0.7** | **0.022** | **82.2%** | **94.4%** | 30.8% | 62.5% | 76.3% | 30.6% |
  | **RetinaFace 0.7** | **0.026** | **82.5%** | **93.7%** | **37.1%** | 60.7% | 77.3% | **41.9%** |
  | RetinaFace 0.8 | 0.016 | – | – | – | – | – | – |

- **Large faces:** RetinaFace 0.7 also finds more of them, 93.9% against 90.5% at 64–128 px and 51 of 51 against
  41 of 45 at 128+ px.
- **Source:** the review's dump of every detection, re-analysed here with the benchmark's own `match_faces`. It
  reproduces the benchmark's 0.140 and 0.130 exactly. The scripts are in `checks/review/`.
- **The cost of a lower threshold:** going from YuNet 0.9 to 0.7 multiplies false positives at kept sizes 22×,
  from 0.001 to 0.022 per image.
  - WIDER cannot say how often a photo, a TV or a poster becomes a lasting "face". The tracker announces a face
    after 3 hits within 0.5 s.
  - YuNet 0.7 produced no tracks on the 66-s eldercare clip; that is weak reassurance.
  - WIDER also leaves many small faces unannotated, so its false positives overstate real false alarms.

**The benchmark's own breakdown, at the proposed `min_face_px` 34** (17 px at 320, 34 at 640): recall by WIDER
attribute over the faces the pipeline would keep, rerun on the laptop on 2026-11-13 at commit 74948c6
(`wider-0.7-pair/`, section 8). Faces in each group in brackets.

| Detector | Detect size | Faces kept | Clean | Turned | Partly hidden | Heavily hidden | Extreme light | Heavy blur | Exaggerated expression |
|---|---|---|---|---|---|---|---|---|---|
| YuNet 0.7 | 320 px | 79.8% (4,265) | **93.3%** (3,042) | 27.5% (397) | 57.0% (302) | 28.4% (356) | 74.9% (255) | 32.4% (105) | 76.3% (173) |
| RetinaFace 0.7 | 320 px | 78.3% (4,319) | 90.9% (3,081) | 31.8% (402) | 52.5% (303) | 28.6% (360) | 73.8% (260) | 38.0% (108) | 74.3% (175) |
| YuNet 0.7 | 640 px | 87.3% (4,265) | 97.6% (3,042) | 40.8% (397) | 74.8% (302) | 44.9% (356) | 85.9% (255) | 46.7% (105) | 89.0% (173) |
| RetinaFace 0.7 | 640 px | **89.5%** (4,298) | 98.0% (3,066) | **59.6%** (401) | 76.8% (302) | 49.0% (359) | 88.7% (257) | 48.6% (107) | 89.7% (174) |

- **At IRO's 320 px the pair is close.** YuNet finds more of the clean faces: 93.3% against 90.9%, about 3
  standard errors apart. The other groups hold 105–402 faces each, so their gaps of up to 6 points are not
  conclusive.
- **Both miss about 7 in 10 turned or heavily hidden faces at 320 px.**
- **At 640 px RetinaFace finds clearly more turned faces:** 59.6% against 40.8%, about 5 standard errors apart.
  But at 640 px it takes 63.6 ms a call on the laptop, against 14.9 at 320.
- **The standard errors are approximate.** They treat the two detectors' faces as independent samples, but
  they are largely the same faces: the 34-px floor in each detector's own pixels keeps slightly different sets.
- **So WIDER does not separate the pair at 320 px.** That leaves cost: the Pi's real-time rows (section 5)
  measure the CPU each one uses, not how well it finds faces.
- **Against the review's figures at 20 px above:** they agree on which detector leads on clean, turned, partly
  hidden and blurred faces. They count faces from 17 px rather than 20, which lowers every figure a little.
- False positives at the kept sizes are the review's, in the table above. This run's per-image times are not
  used: they were taken on 4 threads while other work ran.

### Emotion classifiers

FER2013 PrivateTest, 3,589 faces with the original 7 labels. FER+ is scored on one common basis: the 3,137 of
those faces whose FER+ majority label is not contempt, over 7 classes. ECE is the calibration error, where 0 means
a 70% answer is right 70% of the time. Laptop times are p50 at 1 thread. The Pi column was estimated before the
Pi run; "IRO" is IRO's measured p50 at 1 thread, throttled (section 2, "On IRO's Pi 5").

| Model | FER2013 acc. / macro-F1 | FER+ acc. / macro-F1 | Both keys agree (2,114 faces) | ECE FER2013 / FER+ | Laptop ms | Pi 5 ms | File | Licence |
|---|---|---|---|---|---|---|---|---|
| C1 deepface (IRO's other profile) | 55.8% / 0.545 | 57.2% / 0.481 | 69.5% / 0.598 | 0.280 / 0.274 | 3.7 | 5.2; IRO 3.96 | 6.0 MB | MIT |
| **C2 FER-Plus (vicksam; IRO's default)** | 61.1% / 0.525 | **88.0% / 0.766** | **92.1% / 0.825** | 0.202 / **0.044** | **1.9** | 2.7; IRO 3.64 | 0.7 MB | **none (own robot only)** |
| C3 Mini-Xception | 65.5% / 0.636 | 67.3% / 0.566 | 82.7% / 0.722 | 0.060 / 0.057 | 0.9 | 1.3; IRO 1.59 | 0.2 MB | MIT |
| C4 FER+ VGG13 (Microsoft) | 56.8% / 0.474 | 83.9% / 0.714 | 87.0% / 0.775 | 0.242 / 0.018 | 30.1 | 42.4; IRO 59.5 | 35 MB (int8: 19 MB, −0.1 pp) | MIT |
| C5 MobileNetV3-Small (fine-tuned here) | **67.3% / 0.661** | 68.5% / 0.602 | 84.0% / 0.770 | **0.030 / 0.035** | 2.0 | 2.9; IRO 5.83 | 6.1 MB | BSD-3 code, ImageNet terms |
| C6 EfficientNet-Lite0 (fine-tuned here, 3 epochs) | 63.8% / 0.580 | 69.3% / 0.601 | 82.4% / 0.719 | 0.039 / 0.078 | 7.2 | 10.1; IRO 20.1 | 13.5 MB | Apache-2.0 |
| C7 MobileFaceNet (colour, aligned) | 45.6% / 0.339 | 62.8% / 0.430 | 66.9% / 0.467 | 0.358 / 0.196 | 31.3 | 44.1; IRO 28.0 | 4.8 MB | Apache-2.0; RAF-DB research-only |
| C8 HSEmotion B0 (colour) | 54.5% / 0.508 | 59.5% / 0.507 | 69.2% / 0.601 | 0.139 / 0.101 | 33.0 | 46.4; IRO 82.3 | 16 MB | Apache-2.0; AffectNet research-only |

- **The two label sets.** FER+ relabelled FER2013's faces with 10 taggers each, so it is the cleaner answer key.
  Each label set favours the models trained on it. "Both keys agree" scores the 2,114 faces where FER2013's label
  and FER+'s majority are the same, the faces both keys back. There FER-Plus leads by 5 points.
- **FER-Plus's 88% is not from training on test rows.** It scored 91.0% on 3,589 Training rows, 88.0% on
  PublicTest and 87.7% on PrivateTest (FER+ 8 classes). The FER+ VGG13 reference, trained on FER+ Train only,
  shows the same pattern: 88.2 / 84.8 / 83.5%. Leaked test rows would score near the Training figure. The
  author's reported 87.7% matches our PrivateTest. The check cannot exclude a checkpoint chosen on PrivateTest,
  which would be worth under about a point.
- **C7 and C8 are not ruled out:** they are colour models scored on a grey test set. They also cost 16–17× FER-Plus
  per face.

**At IRO's real gates.** The emotion gates are in `iro-autonomy/configs/iro.toml` and `decider.py:339–341`:

- the decider reacts to a non-neutral emotion at **0.5** or more, held at least 1 s, and steps up at **0.65** and
  **0.85**;
- the reflexes need **0.55**;
- the agent bridge needs **0.6**, held 3 s.

They read the tracker's smoothed probability; the figures below use single-image probabilities as a proxy. (The
45% gate, `min_probability`, belongs to Laya's choice of scene, not to the emotion model.)

| Model | Faces passing 0.5 (non-neutral) | Right, at 0.5 (FER+ / FER2013 / both agree) | Right, at 0.85 |
|---|---|---|---|
| **FER-Plus** | 57.3% | **0.909 / 0.763 / 0.956** | **0.984 / 0.876 / 0.995** |
| FER+ VGG13 | 50.2% | 0.910 / 0.763 / 0.948 | 0.985 / 0.893 / 0.990 |
| MobileNetV3-Small | 60.9% | 0.730 / 0.783 / 0.899 | 0.926 / 0.945 / 0.987 |
| Mini-Xception | 62.5% | 0.716 / 0.761 / 0.886 | 0.922 / 0.915 / 0.982 |
| deepface | 73.5% | 0.550 / 0.602 / 0.710 | 0.668 / 0.711 / 0.823 |

**The negative emotions the profile checks in on** (`negative: [angry, disgust, fear, sad]` in
`configs/emotion*.yaml`), at the 0.5 gate. Each cell
is recall / precision: the share of true faces caught, then the share of calls that were right.

| Model, label set | angry | disgust | fear | sad |
|---|---|---|---|---|
| FER-Plus, FER+ labels | 0.81 / 0.89 | 0.22 / 1.00 (4 calls, 18 faces) | 0.52 / 0.70 | 0.66 / 0.84 |
| FER-Plus, FER2013 labels | 0.44 / 0.73 | 0.07 / 0.80 | 0.12 / 0.81 | 0.31 / 0.53 |
| deepface, FER+ labels | 0.54 / 0.49 | 0.39 / 0.25 | 0.52 / **0.10** (424 calls, 83 faces) | 0.33 / 0.32 |
| MobileNetV3-Small, FER+ labels | 0.69 / 0.72 | 0.56 / 0.43 | 0.63 / 0.23 | 0.42 / 0.45 |
| MobileNetV3-Small, FER2013 labels | 0.47 / 0.72 | 0.49 / 0.93 | 0.34 / 0.64 | 0.43 / 0.61 |

- **FER-Plus calls each emotion about as often as FER+'s taggers do.** Over 3,589 faces:

  | Class | FER-Plus calls | FER+ labels | FER2013 labels |
  |---|---|---|---|
  | sad | 391 | 384 | 594 |
  | fear | 95 | 83 | 528 |
  | neutral | 1,353 | 1,090 | 626 |
  | disgust | 12 | 18 | 55 |

  FER+ moved many of FER2013's sad and fear faces to neutral or surprise. So FER-Plus looks cautious against
  FER2013's labels.
- **The trade-off for IRO:** FER-Plus gives few false comfort scenes. But even by FER+'s own labels it misses
  about a third of sad faces and half the fearful ones. deepface, by contrast, would call "scared" 424 times
  for 83 fearful faces.

**Small faces.** FER2013's crops are 48 px. Downscaled PublicTest crops, scored on FER+ labels:

| Crop width | 48 px | 40 | 34 | 28 | 24 | 20 | 17 |
|---|---|---|---|---|---|---|---|
| FER-Plus | 88.2% | 86.0% | 84.5% | 76.2% | 55.2% | 54.7% | 47.6% |
| deepface | 59.7% | 53.6% | 51.0% | 48.1% | 45.9% | 40.0% | 35.4% |

**int8.**
- No int8 copy built here was faster than its fp32 model on this laptop: Mini-Xception ran at 0.30–0.48×,
  MobileNetV3 at 0.35–0.43× and EfficientNet at 0.79–0.92×.
- The published copies were faster: FER+ VGG13 int8 at 1.03–1.10×, MobileFaceNet int8 at 1.26–1.92×.
- Slowdowns of 2–3× on a CPU with fast int8 instructions point as much at the default static-QDQ recipe
  (`quantize.py`) as at int8 itself, and the Pi run would inherit that recipe.
- YuNet int8 shifts its scores and needs threshold 0.5, which gives 0.83 false positives per image.
- **C5's int8 copy was broken in the main run: 17.0% accuracy.**
  - Cause: one channel of the first convolution reaches |x| 384.6 while the median channel sits near 4.4. The
    single int8 scale then has a step of 3.0, which erases 9 of the 16 channels at layer 1.
  - **Fixed on 2026-11-13** (section 5): `quantize.py` now keeps the stem in float (the first convolution, its
    HardSwish and the first depthwise convolution), and the copy was rebuilt.
  - **Rerun:** fp32 and int8 side by side, laptop on AC, 9–13% other load (`c5-int8-stem-float/`):
    - accuracy: int8 64.6% FER2013 and 65.3% FER+, against fp32's 67.3% and 68.5%, so −2.7 and −3.2 points;
      80.4% where both keys agree (fp32 84.0%, from its `accuracy_probs.npz` with `agree_rows.py`'s method);
      on 1,000 PublicTest faces 63.4% (fp32 65.2%, the old copy 17.5%);
    - ECE: int8 0.028 / 0.032 (fp32 0.030 / 0.035);
    - speed: int8 is slower, 4.70 / 3.52 / 3.61 ms at 1 / 2 / 4 threads against fp32's 1.51 / 1.58 / 1.95 ms.
  - **The rerun was short, so it ran in the laptop's turbo window.**
    - Compare its int8 and fp32 times with each other only. Its fp32 times are not comparable with the main run's
      sustained 2.03 / 3.44 / 3.60 ms.
    - Its own Pi factor (2.87, anchor timed at 69 ms) is not comparable either. Ignore the Pi estimates in its
      `report.md`; the main run's 1.41 stands.

### Person detector and the whole pipeline

- **YOLOv8n person check:**
  - at 320 px it found a person in 36 of 49 demo frames, against 39 of 49 at 640 px. Those frames are distant
    fall footage, not IRO's ≤2 m;
  - per call on IRO's speed frame: **1 thread 40.7 ms wall and 40.7 ms CPU; 2 threads 57.4 ms wall and
    102.6 ms CPU**. One thread is both faster and cheaper here.
- **YuNet per call at 320 px:** 2 OpenCV threads take about as long as 1, but use 1.3–2× the CPU time.
- **IRO's settings, end to end on the laptop:** 640×480, faces at 320 px, emotions 8 times a second, stream at
  10 Hz and 800 px, clips decoded as fast as the pipeline runs.

  | Setup | fps (faces / eldercare clip) | CPU ms per frame (faces / eldercare) |
  |---|---|---|
  | MediaPipe + FER-Plus (today's default) | 72.5 / 144.4 | 18.5 / 8.6 |
  | YuNet 0.7 + FER-Plus, 2 OpenCV threads (IRO's setting) | 50.7 / 73.8 | 35.2 / 25.1 |
  | **YuNet 0.7 + FER-Plus, 1 OpenCV thread** | 46.8 / 71.2 | **22.5 / 15.4** |

  - The MediaPipe row is the benchmark's e2e (CPU % × 10 ÷ fps). The YuNet rows are the review's
    `e2e_yunet07.py`, rerun here.
  - **MediaPipe is the cheapest**, but it reaches only about 1 m.
  - **Peak memory**, fresh process, faces clip, 2 OpenCV threads, with the YOLOv8n 320 person check twice a
    second: YuNet 0.7 + FER-Plus 164 MB; MediaPipe + FER-Plus 207 MB.

### On IRO's Pi 5 (2026-11-13)

**Conditions.**
- **The machine:** IRO itself. Raspberry Pi 5 Model B Rev 1.0, 4 GB, four Cortex-A76 cores at up to 2.4 GHz, Debian 13
  (trixie), kernel 6.18.50+rpt-rpi-2712 with 16 KB pages, governor `ondemand`.
- **The software:** Python 3.13.5 with the laptop's packages (ONNX Runtime 1.31.1, OpenCV 5.0.0.93, MediaPipe 1.2.2,
  NumPy 2.5.4).
- **The run:** `--bench-set "vision.phases=[speed,person,e2e,report]"`, 16:33–17:44, exit 0, no errors.
  - Phase times: speed 1,262 s (the laptop's 907 s), person 24 s, end to end 2,962 s.
  - It was set up in `~/pi_prithiveen/vision-bench/`, without git on IRO, following the user's rules there
    (`pi-setup-2026-11-13/`, section 8).
- **Not run on IRO:**
  - `prepare` and `accuracy`, since accuracy doesn't depend on the machine;
  - `detectors`, since IRO runs the laptop's OpenCV, so YuNet's WIDER numbers stand.
- **Load:** IRO was otherwise idle, at 0.0–0.5% CPU before each phase, with none of its own programs running.
- **It ran hot, so every number below is throttled.**
  - IRO has no fan and runs on a phone charger. The user turned the robot for better airflow before the run.
  - Over the run's 849 five-second samples, the CPU averaged 1.79 GHz of its 2.4 GHz and was below 2.4 GHz in
    93% of them.
  - 82% of the samples read 84 °C or more, with a peak of 89.5 °C.
  - The input stayed between 4.75 and 5.04 V, and no under-voltage flag was set.
  - `vision_results.json` holds each timed loop's clock, temperature and flags, and the report flags them.
  - These are IRO's numbers as it is today. A fan and the 27 W supply would make it faster, most of all at
    1 thread.

**Speed, one call, p50, IRO / laptop:**

| Model | 1 thread (ms) | 2 threads (ms) | Peak RSS, fresh process (MB) |
|---|---|---|---|
| C1 deepface | 3.96 / 3.72 | 3.10 / 4.57 | 101 / 83 |
| **C2 FER-Plus** | **3.64 / 1.90** | 2.20 / 1.80 | 90 / 76 |
| YuNet, 320 px | 13.95 / 8.51 | 10.74 / 7.95 | 91 / 77 |
| RetinaFace, 320 px | 27.55 / 14.92 | 18.93 / 13.68 | 101 / 87 |
| MediaPipe, 320 px (its own threads) | 5.34 / 5.63 | – | 171 / 130 |
| YOLOv8n 320, the person check | 126.0 / 48.5 | 83.6 / 53.5 | 122 / 105 |

- **Against the laptop:** over all 74 rows, IRO took 1.88× the laptop's time at 1 thread, 1.33× at 2 and 1.15× at
  4 (medians). On one thread the laptop is faster per core; on more threads its 15 W limit holds it back.
- **int8 on IRO:**
  - faster than fp32 for C5 (2.1×), C6 (2.7×), C7 (1.2×) and C3 (1.1×), and the same for C4;
  - 7× slower for YuNet's int8 copy, which runs through OpenCV;
  - there is no int8 FER-Plus in the benchmark.
- **The person check's accuracy** is the laptop's exactly: 39, 39 and 36 of the 49 demo frames.

**Real time on IRO.** Each clip played at 30 fps (the faces clip is 435 frames, the eldercare clip 1,982), with
faces detected at 320 px and `min_face_px` 34. CPU is a share of one core.

| Setup | OpenCV threads | CPU, faces / eldercare | CPU ms per camera frame | Frames skipped |
|---|---|---|---|---|
| **YuNet 0.7 + FER-Plus** | **1** | **57% / 47%** | **19.0 / 15.8** | **0 / 0** |
| YuNet 0.7 + FER-Plus | 2 | 72% / 65% | 24.0 / 21.7 | 0 / 0 |
| RetinaFace 0.7 + FER-Plus | 1 | 102% / 92% | 34.1 / 30.5 | 24 / 0 |
| RetinaFace 0.7 + FER-Plus | 2 | 122% / 101% | 40.5 / 33.6 | 0 / 0 |
| MediaPipe + FER-Plus (IRO's profile today) | 1 | 36% / 29% | 12.3 / 9.5 | 0 / 0 |
| YuNet 0.7 + FER-Plus + person check | 1 | 70% / 62% | 23.2 / 20.8 | 43 / 137 |
| RetinaFace 0.7 + FER-Plus + person check | 1 | 102% / 98% | 34.3 / 32.7 | 94 / 288 |

- **The person check:** YOLOv8n 320 twice a second on 1 ONNX Runtime thread, inside the pipeline's thread.
  - It took 97 ms a call (p50), over 29 and 133 calls.
  - Each call holds the loop for about three camera frames, which is where the skipped frames come from.
  - In a thread of its own it would cost about 0.2 of a core and skip none.
- **Two OpenCV threads** change MediaPipe + FER-Plus little: 38% / 30%.
- **The laptop's figures for the same rows** (`realtime-laptop/`):
  - YuNet 70% / 54%, RetinaFace 90% / 81%;
  - with the check, 80% / 70% and 95% / 87%.
  - IRO used less CPU for YuNet than the laptop did. During these rows the laptop sat at its 1.3 GHz sustained
    clock, while IRO ran at 1.5–2.4 GHz.
- **Memory:** each model alone peaks at 90–173 MB on IRO (the speed table above).
  - The end-to-end rows share one process, which peaked at 333–354 MB in the real-time rows, with every pipeline
    loaded in turn. That figure bounds the benchmark process, not any one pipeline.
  - IRO idles at about 0.46 GB used of its 4 GB.
- **Files:** `pi-2026-11-13/` (section 8) has the report, the results, both tables row by row against the
  laptop (`speed_compare.md`, `e2e_compare.md`), and `tables.md`: every model file in the laptop's layout (mean
  latency at 1 thread, peak memory, accuracy, the clock).

**What IRO's run settles:**
- **Detector:** on IRO, RetinaFace costs about 1.8–1.9× YuNet's CPU per frame. It is also the only candidate that
  skips frames at 1 thread without the person check. At 320 px WIDER doesn't separate the two (section 2). So
  YuNet 0.7, unless turned faces at 640 px matter more than CPU.
- **Settings:**
  - 1 OpenCV thread uses 21–28% less CPU than 2 for YuNet, with no frames skipped, so keep `opencv_threads=1`.
  - YuNet 0.7 + FER-Plus takes about half a core at 30 fps, below the 0.8–1.5 Pi cores estimated before the run.
  - The person check has to move into its own thread.
  - CPU doesn't force `camera.fps=15`, but heat might: IRO already sits at its limit at this load.
- **Emotion model:** FER-Plus and deepface cost the same on IRO (3.64 and 3.96 ms), so speed no longer separates
  them; accuracy and calibration still do.

## 3. Recommendation (for the user to agree or change)

**Agreed by the user**, with IRO's numbers in hand (section 7): items 1, 2, 4 and 6 as written, and `camera.fps=15`
for item 5 (2026-11-13). **Item 3 was not taken:** both emotion models stay, switchable as today (confirmed
2026-11-14).

1. **Face detector: YuNet at 0.7 by default. Drop MediaPipe for IRO.** RetinaFace mv1_0.25 at 0.7 was the equal
   candidate for the Pi run to settle. On IRO it costs about 1.8–1.9× YuNet's CPU per frame and skips frames at
   1 thread, so it stays the fallback (section 2, "On IRO's Pi 5").
   - At the sizes the pipeline keeps, the two tie: 0.022 against 0.026 false positives per image, and 82.2%
     against 82.5% recall (94.4% against 93.7% on clean faces).
   - **YuNet's case is CPU:** 8.5 against 14.9 ms per call on the laptop (the benchmark, 1 thread), and it is
     already integrated. On IRO, it takes 13.95 against 27.55 ms per call, and 15.8–19.0 against 30.5–34.1 CPU
     ms per camera frame in real time.
   - **RetinaFace's case:** it finds more turned faces (37.1% against 30.8%), more blurred ones (41.9% against
     30.6%) and more large ones (100% against 91% at 128+ px). It runs on ONNX Runtime like the classifiers,
     so it needs no OpenCV change.
     - Those are the review's figures, at 20 px. The benchmark's own rerun at the proposed 34 px floor finds
       the same leads at 320 px, but too small to be conclusive: 31.8% against 27.5% on turned faces, for
       example (section 2). Only at 640 px is RetinaFace clearly ahead on turned faces.
   - Both give five landmarks; the crop levelling uses only the eyes.
   - **MediaPipe** needs a face about 64 px wide, which is about 1 m with a 70° lens.
   - At 0.9, YuNet misses most faces it could find: 53% of clean faces of 20 px or more.
2. **Settings that go with it.** Set them together; IRO's installer warning and README currently suggest
   `--set emotion.detector=yunet` alone, which under `emotion_fer.yaml` runs YuNet at MediaPipe's 0.5.
   - **`emotion.detector=yunet`** and **`emotion.score_threshold=0.7`**.
   - **`emotion.opencv_threads=1`** (IRO has 2): it cuts the pipeline's CPU per frame by 35–40% (above) for 4–8%
     fewer frames per second. On IRO, in real time, it used 21–28% less CPU than 2 threads, with no frames
     skipped.
   - **`emotion.min_face_px=34`** (today 40):
     - 40 px limits the reach to 1.7 m with a 70° lens (0.84 m with 110°); 34 px reaches 2.0 m (0.99 m with
       110°).
     - FER-Plus loses about 1.5 points at 34 px. Below about 28 px it cannot read faces.
     - Smaller faces are dropped before tracking, not "tracked but not read" as `configs/emotion.yaml`'s comment
       said until 2026-11-13.
   - **The reach figures assume a 15 cm face.** WIDER-style boxes and children's faces are narrower, so they are
     about 10% optimistic.
   - **Detection size stays 320 px.** Detecting at 640 px with a wide lens finds 17-px faces that the classifier
     then cannot read (48%). A wide lens needs a higher camera resolution, or face detection inside the person
     box at full resolution (an idea for the next branch).
3. **Emotion model: keep FER-Plus (C2) and retire deepface.**
   - **Not taken. The user chose to keep both, switchable as today** (confirmed 2026-11-14, section 7). FER-Plus
     stays the installer's default (`IRO_EMOTION=fer`), and `IRO_EMOTION=deepface` picks deepface. The points below
     are why FER-Plus was recommended.
   - **It is best at the decider's real gates:**
     - at 0.5, its calls are right 91% of the time on FER+ labels, 76% on FER2013's and 96% where both agree;
     - deepface's are right 55%, 60% and 71%;
     - at 0.85, FER-Plus is right 98% of the time on FER+ labels, 99.5% where both agree, and 88% on FER2013's.
   - **Where the two answer keys agree** (2,114 faces), it leads with 92.1% (next, FER+ VGG13, 87.0%).
   - **It holds up best as faces shrink.**
   - **It is tiny and fast:** 0.7 MB, and 1.9 ms on the laptop. On IRO it takes 3.64 ms, about the same as
     deepface's 3.96 ms, so speed no longer separates the two.
   - **No leakage** (section 2).
   - **The trade-off to accept:** few false comfort scenes, but about a third of sad faces and half of fearful
     ones are missed even by FER+'s labels.
     - MobileNetV3-Small (C5) catches more sad and fear by FER2013's labels, with far more false calls by
       FER+'s.
     - deepface's "wider score spread" is overconfidence: 424 "fear" calls for 83 fearful faces.
   - **Licences:**
     - FER-Plus has no licence; that is fine on the user's own robot.
     - None of the candidates is clean for a product on its training data. FER2013 has no explicit licence;
       WIDER FACE, RAF-DB and AffectNet are research-only; the ImageNet weights carry ImageNet's terms. Among
       the face and emotion candidates, only MediaPipe, the detector being dropped, has no research-only data
       caveat.
   - **C7 and C8 stay "not ruled out"** until a labelled colour clip is scored.
4. **Person check: YOLOv8n at 320 px, twice a second, on 1 thread**, best in its own thread so its ~40 ms does not
   stall the face loop.
   - On IRO a call takes 97 ms inside the pipeline, and 126 ms alone while throttled. Inside the pipeline's
     thread, it made YuNet skip 7–10% of camera frames.
   - It costs about 0.08 laptop cores, and about 0.2 of a core on IRO.
   - 320 px should do at ≤2 m, where a person fills much of the frame; that is reasoning, not a measurement.
   - Ultralytics' AGPL-3.0 is fine on the user's own robot.
5. **Rates and CPU.** There is no detection-rate setting: the pipeline detects on every frame the camera delivers
   (30 fps).
   - **On the laptop:** YuNet 0.7 + FER-Plus on 1 OpenCV thread costs 15.4–22.5 CPU ms per frame, so 0.46–0.68
     laptop cores at 30 fps.
   - **On IRO (measured, throttled):** 15.8–19.0 CPU ms per frame, so **0.47–0.57 of a core** at 30 fps, before
     Laya and Vosk. It is 0.62–0.70 with the person check in the pipeline's thread. Before the run, the estimate
     was 0.8–1.5 Pi cores.
   - **So CPU alone doesn't force a lower rate.** The two options are **`camera.fps=15`**, which halves the cost,
     and a **detection-rate limiter**, which is code for the next branch (face detection at 10–15 Hz, emotions
     at 8 Hz, the stream at 10 Hz).
   - **Heat might force one.** IRO sits at its 85 °C limit at this load without a fan, and halving the rate halves
     vision's share of it.
   - **The user chose `camera.fps=15`, now** (2026-11-13, section 7). A detection-rate limiter stays an option for
     later.
6. **Stay with fp32 for now.**
   - No self-built int8 copy was faster on the laptop, and FER-Plus and YuNet are already cheap.
   - On IRO, int8 is faster for C5 (2.1×) and C6 (2.7×), but YuNet's int8 copy is 7× slower through OpenCV.
   - There is no int8 FER-Plus in the benchmark.

### Pi memory budget

| Item | Figure | Source |
|---|---|---|
| Perception: one process with YuNet 0.7 + FER-Plus + YOLOv8n 320 | 0.16 GB peak (MediaPipe version 0.21 GB) | measured, on the laptop (Windows); without the HTTP API; Linux on ARM will differ |
| Each vision model alone | 0.07–0.16 GB per fresh process (peak) | measured, on the laptop |
| Each vision model alone, on IRO | 0.09–0.17 GB per fresh process (peak, Linux `VmHWM`) | measured on IRO, 2026-11-13 |
| IRO at idle (desktop, Raspberry Pi Connect, services) | about 0.46 GB used of 4 GB; 3.5 GB available | `free -m` on IRO, 2026-11-13 |
| Laya int8 decider | about 0.8 GB (the model file; its RSS is not measured) | documented (`iro-autonomy/README.md`, `iro.toml`) |
| 3B agent model on Ollama (optional) | about 2.5 GB | documented (`iro-autonomy/README.md`), not measured here |

Not counted above: the OS, the body service, Vosk, camera buffers and the page cache. Read them with `free -m`
on IRO.

- **4 GB Pi:**
  - perception and Laya take about 1.0 GB, leaving about 3 GB for everything else;
  - with the 3B agent it comes to about 3.5 GB, leaving about 0.5 GB, which is too tight;
  - so on 4 GB, run without the agent, or with a smaller agent model.
- **8 GB Pi:** everything takes about 3.5 GB, leaving about 4.5 GB.

Memory does not separate the vision models: each peaks at 0.16 GB or less on its own.

## 4. What waits

- **The Pi run: done on 2026-11-13** (section 2, "On IRO's Pi 5"), thermally throttled throughout. A rerun with a
  fan and the official 27 W supply would show an unthrottled Pi 5. The choices in section 3 don't depend on it.
- **A colour test set.** It decides C7 and C8, and checks the grey models on IRO's own colour frames. A labelled
  clip of the user is one option; ask before turning on any camera.
- **A no-person room recording at YuNet 0.7 against 0.9.** It counts faces that "enter" from photos, a TV or
  posters, which WIDER cannot measure. Again, ask before turning on any camera.
- **The face domain.** FER2013 is mostly frontal, eye-level adult faces, while a small robot looks up at people.
  Elderly faces, glasses and backlight are untested, and that applies to FER-Plus too.
- **IRO's real camera settings:** the lens and its field of view, the resolution, exposure and mounting. They
  are still unread: IRO is connected (2026-11-13), but its camera hasn't been opened, so ask first. Until then,
  the face widths assume a 70° or a 110° lens, and the same command reruns with the real ones.

## 5. Pi runbook

**Before going to the Pi: done on 2026-11-13**, the user having said yes (section 7, question 4). Each fix has
tests; the suite is 278 passed, 3 skipped. A fresh reviewer then checked the change (verdict: ready with fixes), and
its findings are fixed. Later that day the person-check rows of item 3 were added, with their own reviewer
(verdict: ready with fixes, all minor, fixed); the suite is then 280 passed, 3 skipped.
1. **Peak memory on Linux.** `vision_speed.peak_rss_mb` read `ru_maxrss`. On Linux, exec carries the parent's
   high-water mark into the child, so every model would have looked at least as large as the benchmark's parent.
   It now reads `VmHWM` from `/proc/self/status`, which starts fresh at exec. This laptop's figures are not
   affected: Windows' peak working set belongs to each process.
2. **C5's int8 copy.** `quantize.py` keeps MobileNetV3-Small's stem (the first convolution, its HardSwish and the
   first depthwise convolution) in float; the copy is rebuilt and its rows rerun (section 2, int8).
   - Pre-processing inlines each HardSwish into a HardSigmoid and a Mul without names. ONNX Runtime excludes nodes
     by name, so an empty name would exclude every unnamed node at once. `quantize.py` now names every node first,
     so only the stem stays float. The earlier experiment passed two empty names, which kept all 19 inlined
     HardSwishes float; it reached the same 63.4%.
3. **Real-time end-to-end rows** (`e2e.realtime` in `configs/bench_vision.yaml`, about 11 minutes):
   - each clip plays at IRO's 30 fps, and a frame the pipeline is too late for is skipped, as from a live camera;
   - CPU % and CPU ms per camera frame come from the pipeline process's own CPU time over the clip:
     - it includes decoding the file, skipped frames too (about 1 ms a frame on the laptop), and the first
       frames' warm-up;
     - it leaves out the dashboard's HTTP API and IRO's 10 Hz polling of it, which the benchmark does not start;
   - at 1 and 2 threads, with `min_face_px` 34, for YuNet 0.7 + FER-Plus (`configs/vision/yunet07_ferplus.yaml`,
     also added to the throughput rows) and IRO's profile today (MediaPipe + FER-Plus). For MediaPipe the thread
     count sets OpenCV's threads only, not MediaPipe's own.
   - **Claude's calls:**
     - RetinaFace 0.7 + FER-Plus (`configs/vision/retinaface07_ferplus.yaml`) is added too, since question 1
       leaves RetinaFace to the Pi run.
     - The thread count also sets the ONNX Runtime detector's threads (`detector_threads`), which is RetinaFace's
       equivalent of YuNet's OpenCV threads. If RetinaFace is chosen, IRO's settings need
       `emotion.detector_threads=1` as well, to match its 1-thread row.
     - The faces clip is 15 fps, so a new `camera.file_fps` plays a file at 30 fps whatever its own rate. It is off
       by default, and nothing else changes.
   - **Question 2's settings in full**, added after the user's yes on 2026-11-13 (`e2e.realtime.person_check`):
     YuNet 0.7 and RetinaFace 0.7 + FER-Plus on 1 thread with `min_face_px` 34, plus the YOLOv8n 320 person check
     twice a second on 1 ONNX Runtime thread (the throughput rows run it on 2). It takes about 3 minutes.
     - The check runs in the pipeline's own thread, as in the throughput rows, so a frame it delays is skipped.
       In a thread of its own, as section 3 proposes, the pipeline would read some of those frames and use a
       little more CPU. The report sets each such row beside the same settings without the check.
   - **First check on the laptop**, YuNet 0.7 + FER-Plus on the faces clip. This is a functional check, not a
     result, and it was not saved: two 14.5-s runs back to back, on AC, with 22% and 13% other load, so probably
     in the turbo window.
     - at 1 thread: 68% of a core, 22.6 CPU ms per camera frame, 5 of 435 frames skipped;
     - at 2 threads: 118%, 39.3 ms, none skipped.
     - That is close to the review's 22.5 and 35.2 CPU ms per frame. The reviewer's own 1-thread rerun gave 72%
       and 24.2 ms, with 11% other load.
   - **Second check on the laptop: question 2's settings**, saved in `realtime-laptop/` (section 8). Both
     candidates ran on 1 thread, each with and without the check, on both clips: 5.4 minutes back to back, on AC,
     with 11–17% other load. These are the laptop's numbers, not the Pi's.

     | Config | Clip | CPU % without the check | Skipped | CPU % with it | Skipped | Check p50 ms |
     |---|---|---|---|---|---|---|
     | YuNet 0.7 + FER-Plus | faces | 70 | 0 | 80 | 15 | 58.2 |
     | YuNet 0.7 + FER-Plus | eldercare | 54 | 0 | 70 | 67 | 67.6 |
     | RetinaFace 0.7 + FER-Plus | faces | 90 | 1 | 95 | 26 | 62.1 |
     | RetinaFace 0.7 + FER-Plus | eldercare | 81 | 0 | 87 | 89 | 65.4 |

     - The check ran twice a second, as set: 29 calls on the 14.5-s faces clip and 133 on the 66-s eldercare
       clip.
     - Each call took 58–68 ms on 1 thread, against 40.7 ms timed alone (section 2). Here it ran inside the
       pipeline's loop, on the sustained clock.
     - In the pipeline's thread, the check made it skip one frame per call or fewer (0.5–0.9), and the CPU
       rose by 5–16 points. In a thread of its own, the check would cost about 12–14% of a core on this laptop
       (two calls a second), and the pipeline would read those frames.
     - RetinaFace used 15–27 points more of a core than YuNet at the same settings.
4. **Small fixes:**
   - The report's score-quality line now names IRO's emotion gates (the decider at 0.5 held 1 s, the reflexes at
     0.55) instead of Laya's 45% scene gate.
   - `configs/emotion.yaml`'s comment now says a face smaller than `min_face_px` is dropped before tracking.
   - The report gives recall by WIDER attribute over the faces the pipeline would keep:
     - `wider.min_face_px` 34 in IRO's frame, converted to each detector's pixels;
     - all of them, then clean, turned, partly or heavily hidden, extreme light, heavy blur and exaggerated
       expression.
     - `detectors` now also lists `yunet@0.7` and `retinaface@0.7`, the pair that question 1 compares. Their table
       was run on the laptop on 2026-11-13 (section 2, `wider-0.7-pair/`), since the Pi phases skip `detectors`
       unless the Pi's OpenCV differs.
   - Each timed loop records the Pi's real ARM clock before and after (`vcgencmd measure_clock arm`).
   - Each timed loop also reads `vcgencmd get_throttled` before and after. The Flag column says:
     - "throttled 0x…" when a current-state bit is set at the end of the loop;
     - "throttled during 0x…" when a since-boot bit was clear before the loop and is set after it, an episode
       that ended inside it.
     - A since-boot bit already set before a loop cannot show a repeat inside it.

**On the Pi** (as run on IRO on 2026-11-13; `pi-setup-2026-11-13/` has the scripts and logs):
- **Power and cooling:** the official 27 W (5 V, 5 A) supply and an active cooler. IRO ran on a phone charger with
  no fan, and was throttled for nearly the whole run (section 2, "On IRO's Pi 5"). The run records the
  temperature, the ARM clock and `vcgencmd get_throttled` around each timed loop. Reboot first, so the
  since-boot flags start clear.
- **Where:** everything goes inside `~/pi_prithiveen/vision-bench/`, since the user's rule is to develop only in
  `~/pi_prithiveen` on IRO (`iro-robot/README.md` on `iro-companion`).
- **The code, without git on IRO.** The user's rule is that only the laptop's git commits and pushes, and the repo
  is private. On the laptop,
  `git -c core.autocrlf=false archive --format=tar iro-vision-bench -- src configs pyproject.toml README.md`,
  copied over and unpacked into `~/pi_prithiveen/vision-bench/edgewatch/`.
- **What to copy:**
  - `models/emotion/`;
  - all three files in `models/yolo/`. `yolov8n.onnx` is `yolov8n_hailo_640`, the person phase's first model,
    which this list missed until 2026-11-13;
  - `data/vision_bench/clips/`, `data/vision_bench/speed/` and `data/demo/`.
  - They go into the same paths under `~/pi_prithiveen/vision-bench/edgewatch/`. Add `data/vision_bench/wider/`
    if the detectors phase reruns (see the OpenCV note below).
  - `models/emotion/` holds the rebuilt C5 int8 copy, which exists only on the second laptop: `models/` is not in
    git.
  - Send them in pieces of about 60 MB at about 2 MB/s (`scp -l 16000`), each with a checksum. IRO dropped off the
    network once during a 100 MB transfer at full speed.
- **A venv of its own,** with pip's cache inside the folder (`PIP_CACHE_DIR`):
  `python3 -m venv ~/pi_prithiveen/vision-bench/.venv && ~/pi_prithiveen/vision-bench/.venv/bin/pip install -e "$HOME/pi_prithiveen/vision-bench/edgewatch[cv,local]" "opencv-python-headless==5.0.0.93" "onnxruntime==1.31.1" && ~/pi_prithiveen/vision-bench/.venv/bin/pip install --no-deps mediapipe==1.2.2 absl-py flatbuffers && ~/pi_prithiveen/vision-bench/.venv/bin/pip install matplotlib`.
  - pip has all of these as aarch64 wheels for Python 3.13, so nothing compiles.
  - mediapipe 1.2.2 imports `matplotlib` when it loads, which this list missed until 2026-11-13.
- **The one command, detached** so a dropped SSH session does not stop it. IRO has no tmux, so use `setsid nohup`:
  `cd ~/pi_prithiveen/vision-bench/edgewatch && setsid nohup ../.venv/bin/python -m edgewatch bench vision --bench configs/bench_vision.yaml --bench-set "vision.phases=[speed,person,e2e,report]" > ../run.log 2>&1 < /dev/null &`.
  Follow `../run.log`.
  **How long it takes:**
  - The real-time rows take the same time on any machine: 80 s per config and thread count (the 15-fps faces clip
    plays in 14.5 s at 30 fps, the eldercare clip in 66 s). That is 3 configs × 2 thread counts plus the 2
    person-check rows, about 11 minutes.
  - On the laptop these phases took 42 minutes before this change: speed 907 s, person 19 s, e2e 1,610 s. With 8
    more throughput runs and the real-time rows, that is about an hour.
  - On the Pi, expect roughly 1.5–2 hours. This is an estimate: the slow models' loops and the throughput runs
    scale with the Pi's speed, while the fast models' 5-s loops and the real-time rows do not.
  - **Measured on IRO, throttled:** 71 minutes. Speed took 21 minutes, person 24 s and end to end 49 minutes.
- **Accuracy for the ONNX Runtime models does not depend on the machine.** YuNet's WIDER recall depends on the
  OpenCV version: every YuNet number here came from OpenCV 5's engine, for which opencv_zoo points to the newer
  `face_detection_yunet_2026may.onnx`. So wherever the OpenCV differs, add `detectors` to the phases. That means
  IRO's installer venv, and any 4.x.
- **Over SSH:** copy in checksummed pieces (above), run the command over `ssh`, then fetch
  `runs/<stamp>-vision-bench/` back as a tar stream (`ssh iro 'tar -cf - ...' > run.tar`) and check it against a
  `sha256sum` list made on IRO.
- **Leave IRO alone:** `~/pi`, `~/pi2`, `~/robot-venv`, the firmware, the services and the secrets are never
  touched. If IRO's own programs are running, the Flag column shows their load; whether to pause them is the
  user's call.
- **If IRO's installer venv exists by then** (edgewatch's `.venv`, built on apt's `python3-opencv`, which is 4.6
  on Bookworm and 4.10 on Trixie): run the same command there too, with `detectors`. Note
  `python -c "import cv2; print(cv2.__version__)"`. That shows what IRO would really run, including whether its
  OpenCV loads YuNet 2023mar. Then decide which OpenCV IRO ships (pip 5.0.0.93 is what was measured).

## 6. Open items

- **Before the Pi run, in this branch:** the four items in section 5, done on 2026-11-13.
- **For the next branch, `iro-companion`,** which adopts what the user agreed (section 7):
  - switch both of IRO's emotion profiles to the agreed settings, all keys together:
    - `emotion.detector=yunet` and `emotion.score_threshold=0.7`;
    - `emotion.opencv_threads=1` and `emotion.min_face_px=34`;
    - `camera.fps=15`;
    - both emotion models stay, switchable as today: FER-Plus (`configs/emotion_fer.yaml`, the installer's default)
      and deepface (`configs/emotion.yaml`, `IRO_EMOTION=deepface`). RetinaFace 0.7 stays the fallback detector.
  - run the person check (YOLOv8n 320, twice a second) in a thread of its own, on 1 ONNX Runtime thread;
  - fix `install_pi.sh`'s MediaPipe warning and the README's `--set emotion.detector=yunet` fallback;
  - decide the OpenCV IRO runs. The benchmark measured pip's 5.0.0.93 on IRO, while the installer uses apt's
    `python3-opencv`, which is 4.10 on trixie.
  - A detection-rate limiter is optional, for later, if 15 fps turns out too slow or IRO runs too hot.
- **IRO's cooling and power** (hardware, the user's call): it ran at its 85 °C limit, with no fan, on a phone
  charger that the firmware doesn't see as a 5 A supply.
- **Two flagged speed rows were not rerun:** C7 int8 at 2 threads and YuNet int8 at 320 px, 4 threads.
- **C6 had 3 epochs only.** A longer run could lift it a few points; it is not in contention.

## 7. Questions for the user (the consensus)

IRO's numbers are in (section 2, "On IRO's Pi 5", 2026-11-13). Questions 1–3 are put to the user with them.

1. **Detector:** YuNet at 0.7 by default, with RetinaFace at 0.7 as the fallback, and drop MediaPipe for IRO? On
   IRO, RetinaFace costs about 1.8–1.9× YuNet's CPU per frame.
2. **Settings:** `opencv_threads=1`, `min_face_px=34`, and the person check on 1 ONNX Runtime thread in a thread of
   its own? And either `camera.fps=15` now or a detection-rate limiter in the next branch? On IRO the pipeline
   takes about half a core at 30 fps, so a lower rate is for heat more than for CPU.
3. **Emotion model:** keep FER-Plus and retire deepface? That accepts that it misses about a third of sad faces
   (by FER+'s labels) in exchange for few false comfort scenes. On IRO the two cost the same (3.64 and 3.96 ms).
4. **The Pi run:** do the section 5 fixes in this branch now, then run on IRO once it is connected?
   - **The user's answer (2026-11-12):** yes. The fixes were made on 2026-11-13 (section 5), and the run on IRO
     followed that day (section 2, "On IRO's Pi 5"). Questions 1–3 are answered from that practical run, not from
     the laptop estimates.

**The user's answers to questions 1–3, with IRO's numbers in hand: 1a, 2a and 3b.** Each question was put with three
options, the first being the recommendation.
- **2026-11-13:** the questions were first put in a multiple-choice dialog, which the user declined, so its
  selections never reached Claude. Asked again in plain text, the user answered "1a, 2a, 3a".
- **2026-11-14:** the user asked for the dialog's record to be added to their RPi 5 report. Its selections were
  "YuNet 0.7 default (Recommended)", "Those + camera.fps=15 now (Recommended)" and "Keep both switchable". Asked
  which answer to question 3 stood, the user wrote: "mismatch to settle: confirm option "Keep both switchable"".

1. **a:** YuNet at 0.7 by default, RetinaFace 0.7 as the fallback, and MediaPipe dropped for IRO.
   - The others were RetinaFace 0.7 by default, or keeping MediaPipe.
2. **a:** `opencv_threads=1`, `min_face_px=34`, the person check in a thread of its own, and **`camera.fps=15`
   now**.
   - The others were 30 fps with a detection-rate limiter in the companion branch, or 30 fps with a fan for the heat.
3. **b:** keep both emotion models, switchable as today: FER-Plus by default, deepface with `IRO_EMOTION=deepface`.
   - The others were keeping FER-Plus and retiring deepface (the recommendation), or deepface by default.

## 8. Files

`handoff/bench/vision-bench-2026-11-12/`:
- **The main run:**
  - `report.md`: the generated report, with sections 1–9 and all the tables;
  - `vision_results.json`: every number, with each timed loop's conditions;
  - `accuracy_probs.npz`: each model's PrivateTest probabilities with the row indices, so a new metric never needs
    PrivateTest again.
- **`yunet-thresholds/`:** the two extra YuNet runs, `at-0.5/` and `at-0.6-0.7/`, each with its `report.md`
  and `vision_results.json`.
- **`c5-int8-stem-float/`:** the 2026-11-13 rerun of C5 fp32 and its rebuilt int8 copy (accuracy and speed), with
  its `report.md`, `vision_results.json` and `accuracy_probs.npz`.
- **`wider-0.7-pair/`:** the 2026-11-13 WIDER rerun of YuNet 0.7 and RetinaFace 0.7 at 320 and 640 px, with recall
  by WIDER attribute, in its `report.md` and `vision_results.json`.
- **`realtime-laptop/`:** the 2026-11-13 laptop check of question 2's settings: the real-time rows of YuNet 0.7 and
  RetinaFace 0.7 + FER-Plus on 1 thread, with and without the person check, in its `report.md` and
  `vision_results.json`.
- **`pi-setup-2026-11-13/`:** how the benchmark was set up on IRO in `~/pi_prithiveen/vision-bench/`. It has the
  install, smoke-test and power-log scripts and their logs, the pip freeze, the copied files' checksums and the
  smoke test's results, with a README. The smoke test was a check, not a result.
- **`pi-2026-11-13/`:** the run on IRO (2026-11-13, 16:33–17:44, throttled):
  - its `report.md`, `vision_results.json` and `manifest.json`;
  - the end-to-end runs' event logs in `e2e/`;
  - `run.log`, and `power-run.log` (every 5 s: the input voltage, the throttle flags, the temperature and the
    ARM clock in MHz);
  - `speed_compare.md` and `e2e_compare.md`: every row against the laptop's, from `checks/pi_vs_laptop.py` and
    `checks/pi_vs_laptop_e2e.py`;
  - `tables.md`: every model file in the laptop's layout, from `checks/pi_tables.py`. It shows latency (each run's
    mean at 1 thread), peak memory, and the clock at each loop's start and end, all from IRO's run. The accuracy
    columns are the laptop's, since the Pi didn't run the accuracy phases; the emotion accuracies are recomputed
    with `agree_rows.py`'s method. Person found is IRO's own.
- **`checks/`:** the scripts behind the extra checks, each run with the edgewatch venv's Python from the repo root
  (`time_train_batches.py` uses `.venv-torch`):
  - `ferplus_split_check.py`: the leakage check;
  - `agree_rows.py`: "both keys agree";
  - `clock_vs_threads.py`, `sustained_4t.py`: the sustained clock;
  - `int8_variants.py`, `pre_only.py`, `inspect_qdq.py`, `qdq_debug.py`, `channel_ranges.py`, `exclude_stem.py`:
    the cause of C5's int8 collapse;
  - `pipeline_memory.py`: the whole-pipeline memory;
  - `time_train_batches.py`: the 50-batch training timing;
  - `pi_vs_laptop.py`, `pi_vs_laptop_e2e.py`: IRO's rows against the laptop's;
  - `pi_tables.py`: IRO's per-file tables.
- **`checks/review/`:** the adversarial review's scripts, rerun here before their numbers went in:
  - `gates2.py`: precision at IRO's gates, and the negative emotions;
  - `facesize.py`: small faces;
  - `cpu_per_call.py`, `cpu_person.py`, `e2e_yunet07.py`: CPU time per call and per frame;
  - `wider_dump.py`, `wider_eval.py`, `wider_attr.py`: false positives at kept sizes, and recall by WIDER
    attribute.

  The dumped detections are not kept, because loading a pickle can run code. Regenerate them with
  `wider_dump.py` at or below the lowest threshold you evaluate.

Beside them, in `handoff/`:
- `vision-bench-2026-11-12.excalidraw`: one canvas with every model's accuracy, latency, memory and Pi 5 estimate,
  the extra checks and the recommendation. `handoff/tools/make_vision_bench_drawing.py` regenerates it from the files
  above: `python handoff/tools/make_vision_bench_drawing.py handoff/vision-bench-2026-11-12.excalidraw`, with the
  edgewatch venv's Python, from the repo root.
- `vision-bench_worked-2026-11-12.excalidraw`: the user's annotated copy of that drawing, with icons and pictures
  added.
- `vision-bench-models-2026-11-12.docx`: the 22 model files the benchmark ran, by task: 13 emotion, 6 face detector
  and 3 person check.
- `vision-bench-tetrahedra-2026-11-13.excalidraw`: every model as a tetrahedron on latency, memory and accuracy
  axes, one plot per task with the group's average in gray, then each model file on its own against that average.
  `handoff/tools/make_vision_bench_tetrahedra.py` regenerates it, byte for byte, from the results files above. Its
  emotion accuracies, where both keys agree, are `checks/agree_rows.py`'s output, copied into the generator.
