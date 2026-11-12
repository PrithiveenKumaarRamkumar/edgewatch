# IRO vision benchmark: design

Date: 2026-11-10 · Status: **approved by the user on 2026-11-11, including every one of "Claude's
calls"; built from `docs/superpowers/plans/2026-11-11-iro-vision-benchmark.md` and run on 2026-11-12. The
results and recommendation are in `docs/VISION_BENCH.md`, waiting for the user's consensus** · Branch: `iro-vision-bench` (created from
`iro-autonomy-handoff` at 405c2c9) · First committed and pushed on 2026-11-11, before the approval,
so that a session on another machine could continue it.

- **Reviews of this draft (2026-11-11):** `/codex:adversarial-review` approved it with no material
  findings. `/codex:review` was blocked by the laptop's policy (`handoff/codex-review.md`).
- **Research behind it:** [FER data and models](2026-11-10-iro-vision-benchmark-research-fer.md) and
  [Pi 5 runtimes and speeds](2026-11-10-iro-vision-benchmark-research-pi5.md). These hold the exact
  URLs, sizes, input specs and class orders that the build needs.
- **The user's requests, verbatim:**
  [`handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md`](../../../handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md).

## Why

The user's next IRO milestone is a stationary companion that notices a person, looks toward them,
responds appropriately and knows when to stay quiet (driving comes later). Before building it on a
separate branch, the user wants an indicative benchmark of **memory, latency and accuracy** and an
agreed choice of the vision models that best fit IRO's Raspberry Pi 5 and its existing architecture
(`handoff/assets/IRO_Architecture_pi.pdf`; edgewatch's emotion profile → iro body service → `~/pi`
Director). The numbers must be measured, not copied: the table the user pasted earlier quoted 82–88%
FER2013 accuracy, above the best published single model (73.28%, Khaireddin & Chen 2021).

## What the user decided (their words, in chat on 2026-11-10)

- A new branch for this work.
- "An indicative benchmark in terms of model performance: memory, latency and accuracy", then "a
  consensus on what kind of vision model best fits iro's raspberry pi 5 hardware to integrate with its
  existing working architecture".
- Compare "these" models: the ones in the user's pasted analysis (Mini-Xception, MobileNetV2/V3-Small,
  DeepFace's CNN / a VGG, EfficientNet-Lite0, and the detectors MediaPipe, YuNet, YOLOv8n-face,
  RetinaFace).
- Review with `/codex:adversarial-review`.
- The milestone itself goes on a separate branch that the user creates afterwards.
- Said "proceed ahead" to Claude's summary of the approach: three jobs (notice, look, read the
  expression); the candidates below; FER2013 and FER+ for accuracy; latency and memory measured on the
  laptop with the same script to run on the Pi; Pi figures labelled as estimates until then; an
  independent reviewer, since Codex cannot run on this laptop. (That proved half true: see "The
  recommendation and its review".)
- Answered the open questions:
  - **The Pi is not available for a while.** The benchmark ends with laptop numbers and labelled
    estimates; the Pi run comes later.
  - **No second labelled set for now.** The colour-trained classifiers are reported as "not ruled
    out", and any choice involving them stays provisional.
  - **IRO works within about 2 m**, for noticing, looking and reading expressions alike.
- **Approved the design on 2026-11-11**, including every one of "Claude's calls", and added two
  points:
  - **Scope:** "this branch is about benchmarking different vision models for facial emotion
    recognition". Once it is complete and they agree on a choice, the user creates the next branch,
    for developing IRO as a companion.
  - **IRO's real camera settings come later.** The user has no access to IRO now. In later stages
    they will connect to IRO's Pi directly or remotely, and that is when IRO's real camera settings
    become available.

## Constraints

- **The Pi (from the PDF):** a Pi 5 (4× Cortex-A76, 2.4 GHz) with no accelerator listed, powered from a
  phone charger for now, so throttling is possible; RAM size is not stated. Camera: Arducam OV9782 USB,
  MJPEG up to 1280×800.
- **Shared CPU on the Pi:** Vosk speech recognition, sound playback, the scene thread, the board links,
  sometimes the camera web feed; plus Laya for the decider (int8, about 0.8 GB, 2 threads, 1.2–1.4 s
  per decision on this laptop) and optionally Ollama (about 2.5 GB for a 3B model).
- **Interfaces that stay:** edgewatch owns the camera and serves `/state` (faces with x, y, size,
  emotion scores); the body service polls it 10 times a second. The PDF's phase 1 asks for position,
  size and confidence 15+ times a second. The eyes can only look left, right or centre.
- **Runtimes:** ONNX Runtime 1.31.1 (aarch64 wheels exist for Pi OS Bookworm/Python 3.11 and
  Trixie/3.13), OpenCV (YuNet included; pin the same version on laptop and Pi: 5.0.0.93 was installed
  on the second laptop), MediaPipe 1.2.2 installed `--no-deps` as edgewatch already does (aarch64
  wheel exists; import on a Pi not verified). No TensorFlow on that laptop (Python 3.14). PyTorch 2.15
  CPU worked there in `.venv-torch` (git-ignored) for porting and training; rebuild it on the new
  machine (`handoff/README.md`, "Setting up the new machine"). If the new machine pulls a different
  OpenCV, record it and use the same version on the Pi.
- **How IRO's eyes are set to run** (`iro-autonomy/systemd/iro-perception.service`): 640×480 at 30 fps,
  faces detected at 320 px on the long side, 2 OpenCV threads, emotions classified 8 times a second.
  The end-to-end runs use these settings, plus 640-px detection for comparison.
  - These are the settings configured in the repo. IRO's real camera settings (lens and field of
    view, resolution, exposure, mounting) arrive when the user connects to the Pi, directly or
    remotely, in a later stage.
  - The same command then reruns with them, and the two-lens face sizes give way to the real
    lens.
- **The Pi's software today:** the IRO installer has never run on the robot. When it does, it builds
  edgewatch's venv on apt's `python3-opencv` (`--system-site-packages`); Bookworm packages OpenCV 4.6,
  and YuNet's 2023mar model may need 4.8 or later. That is a finding for the report (check
  `cv2.__version__` on the Pi), not something this branch changes.
- **The laptop:** this design was written on a Surface Laptop 3 (i7-1065G7, 4 cores, no GPU), where
  application control blocks unsigned executables, so everything runs as `python -m`. The work moves
  to another machine (handoff, 2026-11-11). Record that machine in the report the same way. Nothing
  in the method depends on the Surface: the Pi factor is taken on whichever machine runs the
  benchmark, on its CPU only, even if it has a GPU. Benchmark on AC power and record the conditions.
- **The user's rules:** measure before claiming and write conditions next to numbers; never switch on
  the webcam or microphone without asking; datasets, weights and footage stay out of git (`data/`,
  `models/`, `runs/` are ignored); the repo stays private; LF line endings; ask before any single
  download over 2 GB.

## Goals

1. For every candidate, measure **accuracy** (where a labelled set applies), **latency** (p50 and p95
   per call, at 1, 2 and 4 threads) and **memory** (file size, parameters, process RSS after loading
   and peak while running).
2. Cover the three jobs the milestone needs: **notice** someone in the room (person detector),
   **look** at them (face detector: position and size), **read** their expression (emotion classifier).
   Facial emotion recognition is the branch's focus (the user, 2026-11-11), so face detectors and
   emotion classifiers get the full treatment. The person detector stays the small side measurement
   described below: its published figure, the demo-frame check, its speed, and its cost when added
   to the face pipeline.
3. Measure end-to-end pipelines (detector + classifier) on 640×480 video: ms per frame, fps, CPU %.
4. One command that runs on the laptop now and unchanged on IRO's Pi later:
   `python -m edgewatch bench vision --bench configs/bench_vision.yaml`. It records the conditions:
   CPU, threads, runtime versions, power state, and on the Pi temperature, `vcgencmd get_throttled`,
   governor and page size. Since the Pi is not available for a while, it ships with a short runbook
   (`docs/VISION_BENCH.md`: what to copy, how to set up the benchmark venv, the one command), so the
   later Pi run needs no new work. The runbook works the same at the robot or over a remote (SSH)
   connection: copy the files, run the command, fetch the report.
5. Every candidate classifier and detector runs through edgewatch's emotion pipeline (selectable in an
   emotion config), so whichever is chosen becomes a config switch for IRO (`IRO_EMOTION_CONFIG`).
6. A written recommendation: which detector, which classifier, which rates (for example a person check
   twice a second and the face pipeline at 10–15 Hz), and the Pi memory budget for both a 4 GB and an
   8 GB Pi (its RAM is unknown), challenged by an independent reviewer before the user sees it.
   It says plainly which parts wait for the Pi run (YuNet, BlazeFace and int8 speeds there) and for a
   colour test set (C7 and C8).

## Non-goals

- Building the milestone's behaviour (attention, policy, listening) or touching iro-autonomy's arbiter,
  safety defaults or decider: that is the user's next branch.
- Chasing state-of-the-art accuracy: one honest run per model with the same data and preprocessing.
- Hardware work (power, sensors) and any driving.

## Anti-goals (failures even if the code works)

- Published or pasted numbers presented as measured; Pi numbers presented as measured before the Pi
  run.
- A benchmark that only runs on the laptop.
- Datasets, weights or footage of people committed to git.
- Rejecting a model on FER2013 accuracy alone when it was trained on colour, higher-resolution faces
  (see "Accuracy data").

## Candidates

Emotion classifiers (C1 and C2 are what IRO runs today):

| | Model | Trained on, classes | Input | Size | Source, licence |
|---|---|---|---|---|---|
| C1 | deepface's CNN | FER2013, 7 | 48×48 grey, [0,1] | 5.9 MB, ~1.5M params | installed; MIT |
| C2 | FER-Plus (vicksam/fer-model) | FER+, 8 | 48×48 grey | 0.7 MB, 0.17M | installed; no licence (own robot only) |
| C3 | Mini-Xception (oarriaga) | FER2013, 7 | 64×64 grey, [−1,1] | 0.87 MB, ~58k | MIT; Keras HDF5, ported to ONNX here |
| C4 | FER+ VGG13 (Microsoft, ONNX zoo), fp32 and its int8 file | FER+, 8 | 64×64 grey, raw 0–255 | 35 / 19.3 MB, 8.76M | MIT; Hugging Face `onnxmodelzoo/emotion-ferplus-8` |
| C5 | MobileNetV3-Small, fine-tuned here | FER2013, 7 | 112×112 | ~6 MB, ~1.5M with a 7-class head | torchvision ImageNet weights (BSD-3; ImageNet terms) |
| C6 | EfficientNet-Lite0, fine-tuned here | FER2013, 7 | 112×112 | ~13 MB, ~3.4M with a 7-class head | `timm/tf_efficientnet_lite0.in1k` (Apache-2.0) |
| C7 | MobileFaceNet FER (OpenCV zoo), fp32 and int8 | RAF-DB, 7 | 112×112 colour, aligned on 5 landmarks (YuNet gives them) | 4.8 / 1.4 MB | Apache-2.0 |
| C8 | HSEmotion EfficientNet-B0 (`enet_b0_8_best_vgaf`) | AffectNet, 8 | 224×224 colour | 16 MB | Apache-2.0 (AffectNet's own terms are research-only) |

No reputable FER2013-trained MobileNet or EfficientNet-Lite weights exist (checked 2026-11-10), so C5
and C6 are trained here on the same data as C1 and C3. MobileNetV3-Small stands for the pasted
"MobileNetV2 / V3-Small" row (Claude's call; V2 only if time allows).

Face detectors: D1 YuNet 2023mar (installed; MIT; fp32 and int8 files), D2 MediaPipe BlazeFace short
range (installed; rated to about 2 m), D3 UltraFace RFB-320 (Linzaer, ONNX, MIT), D4 RetinaFace
MobileNet0.25 (`yakhyo/retinaface-pytorch` v0.0.1 ONNX, MIT; gives 5 landmarks), D5 YOLOv8n-face
(akanametov or lindevs ONNX; GPL-3.0 and Ultralytics' AGPL claim).

Person detector: P1 YOLOv8n (COCO), the ONNX file edgewatch already installs, at 640 and 320 input
(Ultralytics' AGPL, as edgewatch's README already notes).

**Licences:** IRO is treated as the user's personal, non-commercial robot, as the handoff already does
for FER-Plus's missing licence ("fine for the user's own robot"). So D5 is included and models are
chosen on merit; the report lists every model's licence and its training data's terms, so a product
decision can filter later.

## Accuracy data

- **Classifiers:** FER2013 PrivateTest (3,589 faces) with the original 7 labels, and the FER+ majority
  labels for the same rows (3,153 after FER+'s own filter, 8 classes). Source: Hugging Face
  `DerrickUnleashed/FER-2013` (the original `fer2013.csv` with its Usage column, 96 MB compressed;
  check its MD5 against torchvision's `f8428a1edbd21e88f42c73edd2a14f95`) and
  `microsoft/FERPlus/fer2013new.csv` (MIT), aligned **by row position**, never by image name.
  8-class models are scored over the 7 shared classes on FER2013; 7-class models on FER+ rows without
  contempt. FER2013 has no explicit licence (web-scraped research data): kept in `data/` only.
- **Training and selection for C5 and C6:** FER2013 Training rows for training, PublicTest for choosing
  the checkpoint, PrivateTest touched once for the final score. Mini-Xception's published 66% was
  chosen on PublicTest+PrivateTest, so its PrivateTest score is slightly optimistic (say so).
- **Domain caveat:** C7 and C8 expect colour, aligned, higher-resolution faces. On FER2013's 48×48
  grey images they are measured for transfer, not at their best. The user chose no second set for
  now, so they are reported as "not ruled out" rather than ranked on FER2013 alone. A labelled
  recording on IRO's camera (or a public colour set) can be added later through the same command.
- **Face detectors:** recall by face size (bins such as 16–32, 32–64, 64–128, 128+ px) and false
  positives per image on WIDER FACE validation (about 3,200 images; research-only; `data/` only). If
  it cannot be fetched without a login, fall back to a distance sweep built from the face test video.
  IRO works within about 2 m, so the bins that matter are the face sizes at up to 2 m; BlazeFace
  short range (rated to about 2 m) stays eligible, and the 320- versus 640-px detection choice is
  judged on those sizes.
  Also note the face width IRO sees at 0.5, 1 and 2 m at 640×480 and at the 320-px detection size,
  to read the bins against; until the lens is known, for both a 70° and a 110° field of view.
- **Person detector:** its published COCO figure, labelled as published, plus a recall check on
  edgewatch's 49 labelled demo frames (`data/demo`; every one contains a person, so it says nothing
  about false alarms).
- **Score quality for IRO:** besides accuracy and macro-F1 (disgust is rare), report per-class recall,
  the confusion matrix, mean top probability, normalised entropy and calibration error, because Laya
  reads the whole score list and the decider gates on a 45% top probability.

## How latency and memory are measured

- ONNX Runtime CPU, batch 1 (one face or one frame), sequential execution, threads 1, 2 and 4;
  warm-up, then at least 200 runs or 5 s; p50, p95 and mean. OpenCV and MediaPipe detectors measured
  the same way with their own thread settings.
- int8: Microsoft's own int8 file for C4 and OpenCV's for C7 and YuNet; static QDQ quantisation with
  ONNX Runtime (per-channel, about 200 FER2013 Training faces for calibration) for C3, C5 and C6.
  Report accuracy lost and time saved.
- Memory: each model in a fresh subprocess; RSS after imports, after loading, and peak during the
  timed loop.
- End-to-end on the face test video resized to 640×480 and on the eldercare demo video: today's two
  flavours (YuNet + C1, BlazeFace + C2), YuNet + C7 (aligned), the pasted "ultra-fast" pairing
  (UltraFace + Mini-Xception), a "high accuracy" pairing (RetinaFace + C6 or C8), and the cost of
  adding YOLOv8n at 320 twice a second.
- **Pi figures before the Pi run:** factor = 198.69 ms (Ultralytics' published Pi 5 time for YOLOv8n,
  ONNX Runtime fp32, 640) divided by this laptop's time for the same model and settings; applied only
  to fp32 ONNX Runtime latencies, with a ±50% band, labelled "estimate". edgewatch's YOLOv8n file
  comes from Hailo's model zoo, not Ultralytics' own export, which is part of why the band is wide.
  No estimates for int8, OpenCV or MediaPipe (measured ratios range from 0.6× to 5.7×): those cells
  say "needs the Pi run".
- **The Pi run (later, when the user connects to the Pi directly or remotely):** the same command in a
  venv of its own on the Pi (an edgewatch checkout with pip OpenCV pinned to the laptop's version, ONNX Runtime and
  MediaPipe `--no-deps`), with the models and the prepared test files copied from the laptop. `~/pi`, `~/robot-venv`, the services and the
  secrets are not touched. If the IRO installer's venv exists by then, also run once there, to show
  what IRO would really run with apt's OpenCV.

## Where the code goes

- edgewatch, `src/edgewatch/emotion/`: one ONNX classifier wrapper driven by a per-model spec (input
  size, grey or colour, normalisation, alignment, label order) plus new detector wrappers, all
  selectable from an emotion config; `emotion install` fetches the new pretrained files (URL and
  sha256).
- edgewatch, `src/edgewatch/bench/vision.py`: the `bench vision` command, the report
  (`runs/<time>-vision-bench/report.md` and JSON) and the data preparation (FER2013 + FER+ into a
  small `.npz` in `data/`).
- `scripts/` (run in `.venv-torch`): the Mini-Xception port, checked against an independent NumPy
  forward pass as edgewatch's Laya converter is, then by its FER2013 accuracy; fine-tuning C5 and C6;
  ONNX export.
- Tests in edgewatch's style: no downloads or models; tiny synthetic data for preprocessing specs,
  label mapping, FER+ row alignment, metrics, detector matching, report rendering, and the port's
  parity.
- `docs/VISION_BENCH.md`: the results with their conditions and the recommendation.

## The recommendation and its review

After the laptop run, Claude writes the recommendation with its trade-offs and a Pi memory budget.
Two challengers read it before the user does, and their points are fixed or listed in the report:
- **A fresh reviewer agent,** briefed to argue against the recommendation, reads the report, the raw
  results and the code.
- **`/codex:adversarial-review`, which the user asked for.** It reviews a diff: run it before the
  work is committed, so the code and `docs/VISION_BENCH.md` are in the working tree. Once committed,
  run it with `--base iro-autonomy-handoff`. The raw results under `runs/` are git-ignored, so the
  report must carry the numbers it argues from.

On the second laptop this command worked, since it sends the diff itself, while `/codex:review` was
blocked; on a new machine, try both. The recommendation is updated after the Pi run, and after a
colour test set if one appears.

## Time (Claude's estimate, to be checked as it goes)

Setup and downloads under an hour (about 0.6 GB in total, nothing near 2 GB; the largest is WIDER
FACE's validation images, a few hundred MB); the port and
quantisation 1–2 hours; training C5 and C6 is the long part: time one epoch first and cap the total at
about 3 hours of CPU (fall back to 96-pixel input or fewer epochs); the benchmark runs about an hour;
report and review about an hour.

## Claude's calls (check these)

- Adding C4, C7 and C8 to the pasted list, and UltraFace as the fast detector.
- MobileNetV3-Small in place of MobileNetV2; 112-pixel input for C5 and C6.
- Static QDQ int8 for the models without an int8 file.
- WIDER FACE for detector accuracy, the 49 demo frames for the person check.
- The YOLOv8n-based Pi factor and the ±50% band.
- Wiring every candidate into edgewatch's emotion configs (goal 5).
- IRO's service settings (320-px detection, 2 threads, 8 classifications a second) as the baseline.
- A benchmark venv of its own on the Pi, leaving IRO's software untouched.
- Face sizes for two lenses until IRO's is known.
- The branch name.
- (2026-11-11) Putting `/codex:adversarial-review` back into the review step, now that it has been
  seen to run.

## Left to the builder

Training hyperparameters and augmentation within the time cap, report layout, exact repetition
counts, and how the WIDER FACE fallback is built.

## Open questions for the user

None left. The three from the reviewer's read were answered on 2026-11-10 (see "What the user
decided"): no Pi for a while, no second labelled set for now, IRO works within about 2 m.
