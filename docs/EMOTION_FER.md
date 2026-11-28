# Facial emotion recognition, FER-Plus flavour (branch `local-cpu-emotion-fer`)

A second flavour of the live emotion profile ([EMOTION.md](EMOTION.md)). The stream, face tracks,
smoothing, events, check-ins and dashboard are the same; the two models are swapped:

| | `configs/emotion.yaml` | `configs/emotion_fer.yaml` |
|---|---|---|
| Face detector | YuNet (OpenCV) | **MediaPipe Face Detector** (BlazeFace short range), faces within about 1 m (measured, [VISION_BENCH.md](VISION_BENCH.md)) |
| Emotion model | deepface (FER-2013, 7 emotions, ~1.5M parameters) | **vicksam/fer-model** (FER-Plus, 8 emotions with contempt, 0.17M parameters) |
| Runtime | ONNX Runtime | ONNX Runtime (MediaPipe runs BlazeFace itself) |

The FER model is the user's checkout at `~/custom-emotion-model/fer-model`
([vicksam/fer-model](https://github.com/vicksam/fer-model)). Its author reports 87.7% accuracy on
FER-Plus with probability-distribution labels, against deepface-class models trained on the noisier
FER-2013 labels.

**On IRO,** `configs/iro_fer.yaml` holds the settings agreed for the robot. It uses YuNet instead of
MediaPipe, which only finds faces within about 1 m, and the same camera, detector and thread settings as
`configs/iro_deepface.yaml`. They differ from the laptop profile because the Pi benchmark chose them.
See [VISION_BENCH.md](VISION_BENCH.md).

```powershell
git checkout local-cpu-emotion-fer
.\.venv\Scripts\python -m pip install -e ".[cv,dev,local]"
.\.venv\Scripts\python -m pip install --no-deps mediapipe==1.2.2      # see "MediaPipe" below
.\.venv\Scripts\python -m pip install absl-py flatbuffers matplotlib sounddevice
.\.venv\Scripts\python -m edgewatch --config configs/emotion_fer.yaml emotion install   # BlazeFace + others
#   once, in a TensorFlow environment (see "Converting the FER model"):
#   python scripts/convert_fer_model.py --src ~/custom-emotion-model/fer-model --out models/emotion/ferplus_pd.onnx
.\.venv\Scripts\python -m edgewatch --config configs/emotion_fer.yaml emotion run --source 0   # webcam
```

## How the face goes to the model

1. **BlazeFace finds the face.** It returns a square box, a score, and 6 keypoints: two eyes, nose
   tip, mouth and two ears. The frame is first shrunk to at most 640 px.
2. **The crop is levelled.** The eyes level the crop (`align`), exactly as with YuNet.
3. **The crop becomes model input.** It is converted to grayscale, resized to 48×48 with `INTER_AREA`
   and scaled to [0, 1]. That is how fer-model trains (FER's 48×48 grayscale images, `rescale=1/255`)
   and how its own `tflite_utils.py` feeds the model.
4. **The model gives 8 scores.** They are logits, so a softmax turns them into probabilities. The
   graph has no softmax: the rows of raw output sum to −37 to −7.
5. **The answers use the dashboard's words.** FER-Plus's labels (neutral, happiness, surprise,
   sadness, anger, disgust, fear, contempt) are renamed to the profile's words (happy, sad, angry,
   ...), plus `contempt`. Check-ins still count angry, disgust, fear and sad, but not contempt.

## Converting the FER model

The author ships the trained model as Keras `.h5` files and a `.tflite`
(`ferplus_model_pd_best.tflite`, the one in the Android app). On this laptop neither can run in the
main environment:
- TensorFlow has no stable release for Python 3.14.
- LiteRT (`ai-edge-litert` 2.3.0, the standalone TFLite runtime) installs, but its native module
  fails to load: a DLL is missing, most likely the newer VC++ runtime file that also blocks PyTorch.

So the `.tflite` is converted to ONNX once, with `tf2onnx` in a separate Python 3.12 + TensorFlow
2.19 environment. `scripts/convert_fer_model.py` does it and checks the result. On 24 inputs:

| Comparison | Largest difference | Same top class |
|---|---|---|
| ONNX vs the TFLite model (TensorFlow's interpreter) | 4.8e-6 | 24 of 24 |
| The Keras `.h5` vs the TFLite model | 6.2e-6 | n/a |

The model has 173,537 parameters, and the ONNX file is 697 kB.

The conversion ran from a scratch copy of that script; the committed `scripts/convert_fer_model.py`
has the same steps but was not re-run. On a machine where LiteRT loads, point
`emotion.ferplus_model` at the `.tflite` and it runs directly, with no conversion.

`tf2onnx` upgrades protobuf beyond what TensorFlow 2.19 accepts, so give it a venv of its own. In
these sessions it was briefly installed into `~/fv19`, then removed again, and protobuf was put back
to 5.29.6.

The fer-model repository has no license file, so its weights and the converted ONNX stay out of git
(`models/` is git-ignored). Ask its author before using it in a product.

## MediaPipe

`mediapipe` 1.2.2 has a wheel for Python 3.14 on Windows, and its native library loads here (with
edgewatch's `msvcp140` preload). Its package metadata asks for `opencv-contrib-python`, which would
fight the `opencv-python-headless` the other profiles use. The face detector does not need it, so
mediapipe is installed with `--no-deps`, plus the four packages it does import: absl-py,
flatbuffers, matplotlib and sounddevice.

## Measured on this laptop

**Speed.** Measured on the same 29-second 1280×720, 15 fps test video as EMOTION.md, on AC power:

| Flavour | Face detector per frame (typical) | Emotion model per frame | Frames processed / dropped |
|---|---|---|---|
| MediaPipe + FER-Plus | **10.5 ms** | 6.1 ms | 428 / 7 |
| YuNet + deepface (`emotion.yaml`) | 29.8 ms | 6.5 ms | 434 / 1 |

BlazeFace is about 3 times cheaper than YuNet, which leaves room for a 30 fps webcam or a VLM.

**Faces found.** On the 20 test photos, BlazeFace found 23 faces and YuNet 24. BlazeFace missed one
face in the group selfie; it is a short-range model, built for faces near the camera.

**Labels, against deepface.** Same photos, same MediaPipe crops; there is no ground truth, so this
only shows how the two models differ:
- FER-Plus says "happy" on 18 of 23 faces. deepface says it on 13; it calls several faint smiles
  neutral (or once sad), where FER-Plus calls them happy.
- The two agree on 18 of 23 faces.
- A crop margin of 0, 10, 20 or 30% changed only 1 to 3 of the 23 answers, so the default is 0%,
  as in the deepface flavour.

**On the test video.** FER-Plus read the "sad" photo as neutral, about 97%. deepface had read it as
sad, then angry. So this flavour made no check-in on that clip.

## Comparing the two flavours

This branch carries both configs, so one checkout compares them on identical frames:

```powershell
python -m edgewatch emotion record --source 0 --seconds 60 --out data/emotion/me.mp4
python -m edgewatch emotion bench --source data/emotion/me.mp4
#   default --configs configs/emotion.yaml configs/emotion_fer.yaml; report in runs/<time>-emotion-bench/
```

`emotion record` saves the webcam to a local video (`data/` is git-ignored). `emotion bench` plays that
file through each config with every frame processed, no real-time skipping, and reports:
- detector and model timings;
- the frames a face was found in;
- the emotion changes and check-ins;
- the seconds per emotion;
- the seconds on which the first two configs agree.

Agreement is not accuracy: act emotions on purpose and note when, to score them.

`--states [SECONDS]` also saves, per config, what `GET /state` would have served every 0.2 s (or
SECONDS) of clip time, to `<out>/<config>/states.jsonl`: the faces with their boxes and every
emotion's probability, the events, and the picture size. Programs that poll `/state` live can replay
these files to compare the flavours on identical frames. IRO's decider does this with
`python -m iro laya-bench` (iro-autonomy), which feeds each flavour's states to Laya.

On the 29-second test video:

| config | detector ms (typical) | emotion ms (typical) | fps, every frame | seconds by emotion |
|---|---|---|---|---|
| emotion.yaml (YuNet + deepface) | 43.0 | 9.9 | 11.6 | happy 12, angry 7, sad 5, neutral 4 |
| emotion_fer.yaml (MediaPipe + FER-Plus) | 10.5 | 6.2 | 22.5 | neutral 16, happy 11 |

They agreed on 15 of the 27 seconds that both read. `emotion check` compares only deepface's graph
with the deepface package (`backend: onnx`). For the FER model, `scripts/convert_fer_model.py` is the
check against its `.tflite`.

## Limits

- **Not run on the webcam:** that would switch on the user's camera, so it is left to the user.
- **No accuracy measured here:** there are no labelled clips, so neither model has been scored on
  this camera. The author's accuracy is on FER-Plus test images.
- **Weak classes:** per its author, the model is weak on disgust, fear and contempt, which are rare
  in FER-Plus.
- **Short range only:** BlazeFace short range is for faces within about 2 m. For a room camera,
  `detector: yunet` still works with this model.
