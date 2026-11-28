# Facial emotion recognition (branch `local-cpu-emotion`)

The streamed dashboard of the fall profile, with facial emotion recognition instead of fall detection:
the live camera with a box and label on every face, smoothed emotion bars for the largest face, an
emotion timeline, the event log, and a spoken check-in when a negative emotion lasts.

It runs the method of the `facial_reaction` project
([manish-9245/Facial-Emotion-Recognition-using-OpenCV-and-Deepface](https://github.com/manish-9245/Facial-Emotion-Recognition-using-OpenCV-and-Deepface)):
- OpenCV finds the faces.
- [deepface](https://github.com/serengil/deepface)'s emotion model labels each face with one of 7
  emotions: angry, disgust, fear, happy, sad, surprise, neutral.

That project is a 47-line script that calls `DeepFace.analyze` on every face of every frame and shows the
raw label in an OpenCV window. edgewatch adds face tracks, smoothing, events, check-ins, logs, the
web dashboard and an optional vision-language description. It also runs on a locked-down Windows laptop
without TensorFlow.

**On IRO,** `configs/iro_deepface.yaml` holds the settings agreed for the robot: YuNet at 0.7, detection at
320 px, 1 OpenCV thread, faces from 34 px, 15 fps, the person check on and voice off. They differ from this
profile because the camera, detector and thread settings were chosen by the Pi benchmark, not the laptop.
See [VISION_BENCH.md](VISION_BENCH.md).

```powershell
git checkout local-cpu-emotion
.\.venv\Scripts\python -m pip install -e ".[cv,dev,local]"
.\.venv\Scripts\python -m edgewatch --config configs/emotion.yaml emotion install          # 7.4 MB
.\.venv\Scripts\python -m edgewatch --config configs/emotion.yaml emotion run --source 0   # webcam
#   then open http://127.0.0.1:8765/   (Ctrl+C to stop)
.\.venv\Scripts\python -m edgewatch --config configs/emotion.yaml emotion run --source clip.mp4 --hold
.\.venv\Scripts\python -m edgewatch --config configs/emotion.yaml emotion run --source 0 --vlm lfm25-vl-450m-ort-q4-vq8
```

## How it works

```
camera (OpenCV: webcam, file, RTSP)
  ▼
face detector, every frame          YuNet (OpenCV's CNN face detector, default; also finds the eyes)
                                    or Haar (OpenCV's cascade, what facial_reaction uses)
  ▼
face tracks                         IoU matching; a face unseen for 1 s has left
  ▼
face crop                           rotated so the eyes are level, as DeepFace.analyze(align=True)
  ▼
deepface's emotion model            its own ONNX graph on ONNX Runtime, up to 15 times a second per
                                    face, all faces in one batch; fed exactly as DeepFace.analyze feeds it
  ▼
smoothing and events                probabilities averaged over ~0.5 s; a new top emotion must hold
                                    0.8 s to count; events: face entered / left, emotion change, check-in
                                    after 10 s of angry, disgust, fear or sad (one per minute at most)
  ▼
dashboard, voice, logs              web/emotion.html; the browser speaks the check-in
                                    ("You seem sad. Is everything alright?"); runs/<time>-emotion/*.jsonl

optional, on a worker thread: the VLM (LFM2.5-VL-450M) describes the frame on emotion events and every
20 s, and answers questions typed on the dashboard
```

| File | Role |
|---|---|
| `src/edgewatch/emotion/faces.py` | YuNet and Haar detectors, the crop and eye alignment, the model downloads |
| `src/edgewatch/emotion/classifier.py` | deepface's preprocessing and its emotion graph on ONNX Runtime; optional `deepface` backend |
| `src/edgewatch/emotion/tracking.py` | Face tracks, smoothing, hold, check-ins |
| `src/edgewatch/emotion/pipeline.py` | The live loop, the stream, logs and the optional VLM describer |
| `src/edgewatch/emotion/check.py` | `emotion check`: comparison with the deepface package |
| `src/edgewatch/web/emotion.html` | The dashboard |
| `configs/emotion.yaml` | Every setting, commented |

## Facial structure view (optional)

A second image next to the camera on the dashboard: facial landmarks or a face mesh, and how they
move. Turn it on with `emotion run --structure mediapipe|mtcnn|haar`, or with
`emotion.structure.enabled: true` in the config.

```powershell
python -m edgewatch --config configs/emotion.yaml emotion run --source 0 --structure mediapipe
```

| Backend | Draws | Numbers on the dashboard | Needs |
|---|---|---|---|
| `mediapipe` | MediaPipe Face Landmarker: a 478-point mesh (2,556 edges) | yaw, pitch and roll of the head (approximate), blink, jaw open, smile, brow up, the top 5 of its 52 blendshapes | `mediapipe` (installed with `--no-deps`, see EMOTION_FER.md on that branch); `face_landmarker.task`, 3.8 MB |
| `mtcnn` | box and 5 points (eyes, nose tip, mouth corners) | roll, detection score | ONNX Runtime only. deepface's ONNX MTCNN networks (2 MB), with its NumPy pipeline vendored in `emotion/mtcnn.py` (MIT, attributed) |
| `haar` | face, eye and smile boxes | eyes found, smiling | OpenCV's **contrib** build (`opencv-contrib-python-headless`); the cascades are downloaded |

All three show movement:
- each point's velocity since the last pass, as a short line that turns red as it speeds up;
- the path of the face centre over the last 3 s;
- `motion`, the mean point speed in face widths per second. Haar measures it from the face centre,
  because its eye and smile boxes come and go.

The model files are downloaded the first time a backend is used.

**How it runs.** The view runs on its own thread: it takes the newest frame when it is free (5 passes a
second by default) and never blocks the emotion loop. It does share the CPU, though. On the 4-core
laptop, on battery, the 29-second test video gave:

| `--structure` | Emotion-loop frames (of 435) | YuNet per frame (typical) | Structure pass |
|---|---|---|---|
| off | 337 | 43 ms | – |
| mediapipe | 211 | 64 ms | 50 ms |
| mtcnn | 229 | 64 ms | 151 ms |
| haar | 215 | 65 ms | 153 ms |

With the view on, `opencv_threads: auto` gives the face detector 2 threads instead of 4.

**What each backend gets wrong.** On test photos, Haar's smile cascade was unreliable: it called a
smiling face "not smiling" and a neutral one "smiling". MediaPipe's numbers were the most consistent;
a smiling face scored 0.49–0.87 on smile.

## Why not call deepface directly

The tracking and dashboard could wrap `DeepFace.analyze`. Two reasons to run deepface's model directly
instead:
- **This laptop can't run TensorFlow.** Python 3.14 only has a TensorFlow release candidate, and the old
  VC++ runtime blocks it, as it blocks PyTorch.
- **One OpenCV install.** deepface would add `opencv-contrib-python-headless` next to the
  `opencv-python-headless` the other profiles use, and the two packages overwrite each other.

deepface publishes the emotion model as an ONNX graph (`facial_expression_model_weights.onnx`,
5.95 MB). Since 0.0.104 it runs that graph itself whenever TensorFlow and PyTorch are missing.
edgewatch downloads the same file and repeats `DeepFace.analyze`'s preprocessing step by step:
1. scale the crop to [0, 1];
2. fit it into 224×224 with black padding;
3. convert it to grayscale;
4. shrink it to 48×48.

`emotion.backend: deepface` calls the deepface package instead (`pip install deepface`).

## Checked against the deepface package

`emotion check` runs both on the same photos. It was run in a separate venv with deepface 0.0.104
(`.venv-deepface`: its ONNX engine, OpenCV 5 contrib), on 20 of deepface's own test photos (24 faces,
including a couple and a group selfie):

| Comparison | YuNet | Haar |
|---|---|---|
| Same face crops through both: same top emotion | 24 of 24 | 29 of 29 |
| Same face crops: largest probability difference | 8.5e-8 | 1.3e-7 |
| Each photo through deepface's own detection and alignment vs edgewatch's: faces matched | 24 of 24 | 24 of 26 |
| Same top emotion on matched faces | 20 of 24 | 19 of 24 |
| Median largest probability difference | 0.05 | 0.12 |

- **Given the same crop, the result is deepface's to 1e-7.**
- **The whole path differs only in the crop.** When aligning, deepface pads the photo with a black
  border of half its size before detection. Its detector therefore sees a large photo at about half the
  resolution, and its face boxes differ from edgewatch's (overlap 0.82–0.99). On borderline expressions
  the crop decides the label: one photo reads neutral with deepface's crop and happy with edgewatch's.
- **Haar is the noisier detector.** In one photo it found a "face" in the lace of a dress, which the
  model then read as fear. deepface's own Haar path finds it too; YuNet finds only the real face.

## Speed on this laptop

Surface Laptop 3 (i7-1065G7, 4 cores), on AC power at 20% charge, so possibly throttled. Measured on a
29-second 1280×720 video at 15 fps made from those photos:

| Setup | Face detector per frame (typical) | Emotion model per frame | Frames dropped |
|---|---|---|---|
| YuNet, 4 OpenCV threads (default without the VLM) | 29.8 ms | 6.5 ms | 1 of 435 |
| YuNet, 2 OpenCV threads | 38.5 ms | 5.9 ms | 14 of 435 |
| YuNet, 1 thread, with the VLM describing | 40.4 ms | 5.6 ms | 105 of 435 |

- **Speed with the VLM:** each description took 1.9–2.8 s; 9 were made during the video.
- **If the webcam can't keep up:** a webcam at 30 fps gets about 40 ms of work per frame here, so
  expect roughly 20–25 fps (an estimate, not measured). `emotion.detect_max_side: 320` gives YuNet a
  quarter of the pixels (not measured either); faces at webcam distance are large enough for it.

The webcam itself was not run in these sessions, because that would switch on the user's camera.

## Events on the test video

| Video time | Event |
|---|---|
| 0.5 s | face #1 in view |
| 0.8 s | #1 → happy (100%) |
| 5.1 s | #1 happy → neutral (91%) |
| 9.4 s | #1 neutral → sad (46%) |
| 14.3 s | #1 sad → angry (42%) |
| 18.6 s | #1 negative for 10 s (sad, then angry): check-in |
| 21.5 s | faces #2–#4 in view; the group selfie, all happy |

The sad photo shows the model's instability: as the video zooms in slowly, its top emotion moves from
sad to angry. That is why a check-in counts a streak of any negative emotion, not of one.

## Limits

- **Tracking across cuts:** the tracker matches faces by overlap only. A video cut can hand one
  face's track to another face, as happened at the selfie.
- **What the model can read:** deepface's emotion model was trained on FER-2013, 48×48 grayscale
  faces mostly in posed or exaggerated expressions. Subtle, natural expressions are read less
  reliably, and glasses, side views and poor light make it worse. Smoothing hides frame-to-frame
  flicker, not systematic errors.
- **Haar needs a different OpenCV build:** OpenCV 5 keeps `CascadeClassifier` only in the contrib
  build, so `detector: haar` needs `opencv-contrib-python-headless` in place of
  `opencv-python-headless`. YuNet works with either.
- **The VLM description is weak on faces:** the 450M VLM described the sad photo as "a neutral
  facial expression". It describes what the person is doing; it doesn't judge emotions better than
  the emotion model.
- **Licenses:**
  - `facial_reaction`'s own license allows non-commercial use only; no code was copied from it.
  - deepface is MIT; YuNet is MIT (opencv_zoo); the Haar cascades ship with OpenCV.
  - The emotion model was trained on FER-2013, a research dataset. Check its terms before any
    commercial use.
- **Privacy:** everything runs on the machine. The dashboard listens on 127.0.0.1 only, and the logs
  are text (events, per-second emotions, timings); no images are written.


## Other emotion models (catalog)

`edgewatch/emotion/catalog.py` lists every candidate emotion model once: its file and sources, input
spec, labels, training data and licence. One wrapper (`onnx_classifier.py`) runs any of them, so a config
picks a model by key:

```yaml
emotion:
  backend: catalog
  model: mobilefacenet      # a key from the table below
```

- `python -m edgewatch emotion install --catalog` fetches every catalog file: all the detectors and
  classifiers and the porting sources, not only the ones a config names (plain `emotion install` fetches
  those). Each file is checked against its pinned size and sha256 when it is fetched: a wrong download is
  deleted and refused, and a wrong file already present is deleted and downloaded again. A file that fails is
  reported and the others still come; the command then exits with 1. Built files (the fine-tuned and int8
  models, Mini-Xception) say how to make them if they are missing. Loading a model only checks that its file
  is there.
- Output kinds were read off the real files. The four measured downloads (FER+ VGG13, MobileFaceNet and its
  int8 copy, HSEmotion) end in logits, as do the two models fine-tuned here, so the wrapper takes a softmax.
  Mini-Xception's port ends in its own softmax (`outputs: probs`), so the wrapper only renormalises it.
- A graph with a fixed batch of 1 gets one face per run. Crops of any size work, down to a sliver.
- MobileFaceNet is trained on aligned faces, so it brings its own crop: the detector's five landmarks warped
  onto the ArcFace template (YuNet gives them; a face without landmarks falls back to the plain crop).
  The pipeline uses a classifier's own `crop` when it has one.

| key | model | classes | input | trained on | licence |
|---|---|---|---|---|---|
| `deepface` | deepface emotion CNN | 7 | 48 px grey | FER2013 7 | MIT |
| `ferplus` | FER-Plus (vicksam/fer-model) | 8 | 48 px grey | FER+ 8 | no licence (own robot only) |
| `mini_xception` | Mini-Xception | 7 | 64 px grey | FER2013 7 | MIT |
| `mini_xception_int8` | Mini-Xception int8 | 7 | 64 px grey | FER2013 7 | MIT |
| `ferplus_vgg13` | FER+ VGG13 (ONNX model zoo) | 8 | 64 px grey | FER+ 8 | MIT |
| `ferplus_vgg13_int8` | FER+ VGG13 (ONNX model zoo) int8 | 8 | 64 px grey | FER+ 8 | MIT |
| `mobilenetv3_small` | MobileNetV3-Small | 7 | 112 px grey3 | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| `mobilenetv3_small_int8` | MobileNetV3-Small int8 | 7 | 112 px grey3 | FER2013 7, fine-tuned here from torchvision ImageNet weights | BSD-3 code, ImageNet terms |
| `efficientnet_lite0` | EfficientNet-Lite0 | 7 | 112 px grey3 | FER2013 7, fine-tuned here from timm/tf_efficientnet_lite0.in1k | Apache-2.0 |
| `efficientnet_lite0_int8` | EfficientNet-Lite0 int8 | 7 | 112 px grey3 | FER2013 7, fine-tuned here from timm/tf_efficientnet_lite0.in1k | Apache-2.0 |
| `mobilefacenet` | MobileFaceNet (OpenCV zoo) | 7 | 112 px rgb, aligned 5-point | RAF-DB 7 | Apache-2.0 (RAF-DB is research-only) |
| `mobilefacenet_int8` | MobileFaceNet (OpenCV zoo) int8 | 7 | 112 px rgb, aligned 5-point | RAF-DB 7 | Apache-2.0 (RAF-DB is research-only) |
| `hsemotion_b0` | HSEmotion EfficientNet-B0 | 8 | 224 px rgb | AffectNet 8 | Apache-2.0 (AffectNet is research-only) |

## Face detectors

`emotion.detector` picks one. Every detector reports `input_scale(h, w)`, the x-scale of the image it
reads, so the benchmark can bin face widths in the detector's own pixels.

| `detector` | model | landmarks | defaults | fixed input | licence |
|---|---|---|---|---|---|
| `yunet` | YuNet 2023mar (OpenCV) | 5 | score 0.9, NMS 0.3, `detect_max_side` 640 | no | MIT |
| `yunet` + `yunet_model: face_detection_yunet_2023mar_int8.onnx` | YuNet int8 | 5 | as above; it scores the test face 0.89, so lower `score_threshold` (0.5 works) | no | MIT |
| `mediapipe` | BlazeFace short range | no (eyes only) | score 0.5, `detect_max_side` 640 | no | Apache-2.0 |
| `haar` | OpenCV cascade | no (eyes sometimes) | scale 1.1, neighbours 5, min 30 px | no | Apache-2.0 |
| `ultraface` | UltraFace RFB-320 (Linzaer) | no | score 0.7, NMS 0.3 | 320x240; ignores `detect_max_side` | MIT |
| `retinaface` | RetinaFace MobileNet0.25 (yakhyo) | 5 | score 0.6, NMS 0.4, `detect_max_side` 640 (sides rounded up to 32) | no | MIT |
| `yoloface` | YOLOv8n-face (lindevs export) | no (this file has 5 channels) | score 0.5, NMS 0.45 | 640x640 letterbox; ignores `detect_max_side` | MIT file, but Ultralytics claims AGPL-3.0 for YOLOv8 models and derivatives |

- `detector_threads` (default 2) sets the ONNX Runtime threads of the three ONNX detectors.
- `emotion install --catalog` fetches their files; a missing file raises an error that names that command.
- RetinaFace's `conf` output is already softmaxed by the exported graph (rows sum to 1 on the test video).
