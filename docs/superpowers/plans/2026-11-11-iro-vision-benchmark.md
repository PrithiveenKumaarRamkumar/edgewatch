# IRO Vision Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command, `python -m edgewatch bench vision --bench configs/bench_vision.yaml`, measures the
memory, latency and accuracy of the candidate face detectors and emotion classifiers (plus a small
person-detector side measurement). It runs on this machine now and unchanged on IRO's Pi 5 later. It
ends in a written recommendation, and every candidate becomes selectable in an emotion config.

**Architecture:**
- **One catalog drives the models:** `edgewatch/emotion/catalog.py` describes every candidate. One
  generic ONNX classifier and three new ONNX face detectors use it, and they plug into the existing
  `make_classifier` / `make_detector` factories, so `EmotionPipeline` runs them unchanged.
- **The benchmark lives in `edgewatch/bench/vision*.py`.** It prepares FER2013, FER+ and WIDER FACE
  locally, scores accuracy, and times each model in a fresh subprocess. It also runs end-to-end
  pipelines with IRO's camera-service settings, turns fp32 ONNX Runtime times into labelled Pi
  estimates, and renders `report.md`.
- **PyTorch work happens in `.venv-torch`,** through `scripts/`: porting Mini-Xception, fine-tuning
  MobileNetV3-Small and EfficientNet-Lite0, and exporting YOLOv8n.

**Tech Stack:**
- **edgewatch's venv:** Python 3.11+, NumPy, OpenCV (`cv2`, YuNet), ONNX Runtime CPU (including
  `onnxruntime.quantization`), `onnx`, MediaPipe 1.2.2 (`--no-deps`), psutil, pytest.
- **`.venv-torch` only:** PyTorch CPU, torchvision, timm, h5py, ultralytics.

**Spec:** `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md` (approved 2026-11-11).
URLs, byte sizes, input specs and class orders come from
`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-fer.md` and `...-research-pi5.md`.
Read all three before starting.

## Global Constraints

- **Branch `iro-vision-bench`.**
  - The scope is benchmarking vision models for facial emotion recognition. The person detector is
    a small side measurement.
  - Never touch iro-autonomy's arbiter, its safety defaults or its decider.
- **Commits:** commit or push only when the user asks. Each task ends with a checkpoint: `git add`
  its files and note the suggested message. Commit only if the user has okayed commits for this plan.
- **Line endings:** LF (`.gitattributes` enforces it for `.py` and `.yaml`).
- **Webcam and microphone:** never opened.
- **Downloads:** ask before any single download over 2 GB. The planned total is about 0.6 GB; the
  largest file is `WIDER_val.zip` at 362,752,168 bytes.
- **Long runs need the user's go-ahead first:** the Task 8 training (about 3 h of CPU) and the Task 15
  benchmark (about 2 h). Run both on AC power.
- **Kept out of git:** `data/`, `models/` and `runs/`. Never force-add files from them.
- **edgewatch's venv has no PyTorch and no TensorFlow.** PyTorch work runs only in `.venv-torch`,
  through `scripts/`.
- **Command names used below:**
  - `py` means edgewatch's venv Python: `.venv/bin/python`, or `.venv\Scripts\python` on Windows.
  - `tpy` means `.venv-torch`'s Python.
  - Run everything as `py -m ...`, because both laptops blocked console-script launchers.
- **Windows:** call `winrt.import_onnxruntime()` (or `winrt.ensure_msvc_runtime()`) before
  `import onnx`, in any process that also loads onnxruntime.
- **Runtimes:** ONNX Runtime with `CPUExecutionProvider`. Use the same OpenCV version on the laptop
  and the Pi; record which version that is. MediaPipe is 1.2.2, installed with `--no-deps`.
- **IRO baseline settings** (`iro-autonomy/systemd/iro-perception.service`): `camera.width=640`,
  `camera.height=480`, `camera.fps=30`, `emotion.detect_max_side=320`, `emotion.opencv_threads=2`,
  `emotion.classify_fps=8`, `incident.voice.enabled=false`. Every run with 320-px detection also runs
  with 640 px for comparison. IRO's real camera settings arrive later, when the user connects to the
  Pi directly or remotely.
- **Latency:**
  - ONNX Runtime on the CPU, batch 1, sequential, at 1, 2 and 4 threads.
  - Warm up, then time at least 200 runs or 5 s.
  - Report p50, p95 and the mean.
- **Memory:**
  - Each model runs in a fresh subprocess.
  - Record RSS after imports, after loading, and the peak during the timed loop.
  - Also record the file size and the parameter count.
- **Pi estimates:**
  - factor = 198.69 ms ÷ this machine's time for YOLOv8n ONNX fp32 at 640 (Ultralytics' export, 4
    threads, `session.run` only);
  - apply it only to fp32 ONNX Runtime latencies, with a ±50% band, labelled "estimate";
  - cells for int8, OpenCV and MediaPipe say "needs the Pi run".
- **Accuracy data:**
  - FER2013 PrivateTest: 3,589 faces with the original 7 labels.
  - The FER+ majority labels for the same rows: 3,153 after FER+'s filter, 8 classes.
  - Align the two files by row position, never by image name.
  - 8-class models are scored over the 7 shared classes on FER2013. 7-class models are scored on the
    FER+ rows without contempt.
- **Training C5 and C6:**
  - FER2013 Training rows train, and PublicTest picks the checkpoint. PrivateTest is touched once, by
    the benchmark.
  - Input is 112 px.
  - Cap both together at about 3 h of CPU. If that's too slow, fall back to 96 px or fewer epochs.
- **int8 models:**
  - Microsoft's own file for C4; OpenCV's for C7 and YuNet.
  - Static QDQ, per-channel, calibrated on about 200 FER2013 Training faces, for C3, C5 and C6.
  - Report the accuracy lost and the time saved.
- **Face detectors:**
  - Score them on WIDER FACE validation: recall by face width (<16, 16–32, 32–64, 64–128 and 128+ px,
    in the pixels the detector was given) and false positives per image.
  - IRO works within about 2 m. Tabulate face widths at 0.5, 1 and 2 m, for a 70° and a 110° field of
    view, at 640 px and at 320 px.
- **Person detector:**
  - Ultralytics' published COCO figure, labelled "published".
  - Recall on the 49 demo frames (`data/demo/samples.jsonl`; every one contains a person).
- **Score quality:** accuracy, macro-F1, per-class recall, the confusion matrix, mean top
  probability, normalised entropy and calibration error.
- **The report:**
  - lists each model's licence and its training data's terms;
  - says that Mini-Xception's published 66% was chosen on PublicTest+PrivateTest.
- **Tests follow edgewatch's style:**
  - no downloads or model files;
  - stand-in ONNX graphs are built with `edgewatch.decision.laya_onnx._onnx()`, with
    `model.ir_version = 10`, as in `tests/test_emotion_fer.py`;
  - any test that needs a real file is `skipif` when the file is missing.

## Review Focus

1. **Tiny or thin face crops** (8×8 px, or 2×300 after clipping at the frame edge): every classifier
   still returns valid probabilities. Test in Task 3: `test_tiny_and_thin_crops_still_answer`.
2. **More faces than a fixed-batch-1 graph takes** (C4, C7): the faces are looped, one row per face.
   Test in Task 3: `test_batch1_graph_is_fed_one_face_at_a_time`.
3. **Frames whose aspect ratio differs from a detector's fixed input** (1280×720 into UltraFace's
   320×240 or YOLO-face's 640×640): boxes and landmarks land back in frame pixels. Tests in Task 4:
   `test_ultraface_maps_normalised_boxes_to_the_frame` and
   `test_yoloface_keypoints_follow_their_box`.
4. **A truncated download or a changed upstream file:** refused and deleted, never benchmarked. Test
   in Task 1: `test_verify_accepts_the_right_file_and_deletes_a_wrong_one`.
5. **A machine without the laptop's sensors** (a Pi with no battery but with `vcgencmd`, or a desktop
   with neither): conditions are recorded as missing, without a crash. Test in Task 14:
   `test_conditions_survive_missing_sensors`.

---

### Task 1: Model catalog, verified downloads, `emotion install --catalog`

**Files:**
- Create: `src/edgewatch/emotion/catalog.py`
- Modify: `src/edgewatch/cli.py` (the `emotion` parser gets `--catalog`; the install branch of
  `cmd_emotion`)
- Test: `tests/test_vision_catalog.py`

**Interfaces:**
- Consumes: `edgewatch.models.download(url, dest, expected_size=None)`, and `EMOTIONS` /
  `FERPLUS_LABELS` from `emotion/classifier.py`.
- Produces:
  - `ModelFile(name: str, urls: tuple[str, ...], size: int | None, sha256: str | None, how: str = "")`,
    a frozen dataclass. `urls == ()` means the file is built or copied locally, and `how` says how.
  - `ClassifierSpec`, a frozen dataclass:
    - `key: str`, `title: str`, `file: ModelFile`;
    - `labels: tuple[str, ...]`, the output order in the profile's words;
    - `size_px: int`, `colour: str` (`"grey"`, `"grey3"` or `"rgb"`), `layout: str` (`"nchw"` or
      `"nhwc"`);
    - `scale: float`, `mean: tuple[float, ...]`, `std: tuple[float, ...]`;
    - `interpolation: str` (`"area"`, `"linear"` or `"cubic"`);
    - `outputs: str` (`"probs"` or `"logits"`), `batch1: bool`, `align: str` (`"crop"` or
      `"five_point"`);
    - `precision: str` (`"fp32"` or `"int8"`), `runtime: str` (`"ort"` or `"opencv"`);
    - `trained_on: str`, `licence: str`, `builtin: str | None = None` (`"deepface"` or `"ferplus"`
      reuse the existing classes).
  - `DetectorSpec(key, title, file: ModelFile, kind: str, landmarks: bool, precision: str, runtime: str, licence: str)`.
    `kind` is one of `"yunet"`, `"mediapipe"`, `"ultraface"`, `"retinaface"`, `"yoloface"`.
  - `CLASSIFIERS: dict[str, ClassifierSpec]`, `DETECTORS: dict[str, DetectorSpec]`,
    `PERSON: dict[str, ModelFile]`, `SOURCES: dict[str, ModelFile]` (porting inputs),
    `PROFILE_WORDS = frozenset(EMOTIONS) | {"contempt"}`.
  - `sha256_file(path: Path) -> str`.
  - `verify(path: Path, f: ModelFile) -> str`. It returns the digest. On a size or sha256 mismatch it
    deletes the file and raises `ValueError`.
  - `fetch(f: ModelFile, directory: Path) -> Path`. A present, verified file is returned without
    downloading. Otherwise it tries each URL in order, then verifies. A built file that is missing
    raises `FileNotFoundError(f"{f.name} missing: {f.how}")`.
  - `needed(ecfg: dict) -> list[ModelFile]`: the catalog files a config's detector and model need.

Catalog values. Sizes come from the research notes; `sha256` stays `None` until Step 7. The label
tuples use `EMOTIONS = (angry, disgust, fear, happy, sad, surprise, neutral)` and
`FERPLUS_LABELS = (neutral, happy, surprise, sad, angry, disgust, fear, contempt)`.

| key | file (bytes) | source | labels | input (size, colour, layout, scale, mean, std, interp.) | outputs, batch1, align, precision/runtime | trained on; licence |
|---|---|---|---|---|---|---|
| `deepface` | `facial_expression_model_weights.onnx` (5,947,004) | `faces.MODEL_FILES["emotion"]` URLs | EMOTIONS | builtin `deepface` | builtin; crop; fp32/ort | FER2013 7; MIT |
| `ferplus` | `ferplus_pd.onnx` (697,379) | `how`: copy `handoff/assets/ferplus_pd.onnx` | FERPLUS_LABELS | builtin `ferplus` | builtin; crop; fp32/ort | FER+ 8; no licence (own robot only) |
| `mini_xception` | `mini_xception.onnx` (built) | `how`: `tpy scripts/port_mini_xception.py` (Task 7) | EMOTIONS | 64, grey, nchw, 1/255, (0.5), (0.5), linear | probs, no, crop, fp32/ort | FER2013 7; MIT |
| `mini_xception_int8` | `mini_xception_int8.onnx` (built) | `how`: `py -m edgewatch.emotion.quantize` (Task 9) | EMOTIONS | as `mini_xception` | probs, no, crop, int8/ort | as above |
| `ferplus_vgg13` | `emotion-ferplus-8.onnx` (35,040,571) | `https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx` | FERPLUS_LABELS | 64, grey, nchw, 1.0, (0), (1) (raw 0–255; the graph normalises), linear | logits, yes, crop, fp32/ort | FER+ 8; MIT |
| `ferplus_vgg13_int8` | `emotion-ferplus-12-int8.onnx` (19,300,656) | `https://huggingface.co/onnxmodelzoo/emotion-ferplus-12-int8/resolve/main/emotion-ferplus-12-int8.onnx` | FERPLUS_LABELS | as above | logits, yes, crop, int8/ort | as above |
| `mobilenetv3_small` | `mobilenetv3_small_fer2013.onnx` (built) | `how`: `tpy scripts/train_fer_cnn.py --arch mobilenetv3_small` (Task 8) | EMOTIONS | 112, grey3, nchw, 1/255, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), linear | logits, no, crop, fp32/ort | FER2013 7, fine-tuned here from torchvision ImageNet weights; BSD-3 code, ImageNet terms |
| `mobilenetv3_small_int8` | `mobilenetv3_small_fer2013_int8.onnx` (built) | Task 9 | EMOTIONS | as above | logits, no, crop, int8/ort | as above |
| `efficientnet_lite0` | `efficientnet_lite0_fer2013.onnx` (built) | `how`: `tpy scripts/train_fer_cnn.py --arch efficientnet_lite0` (Task 8) | EMOTIONS | 112, grey3, nchw, 1/255, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), linear | logits, no, crop, fp32/ort | FER2013 7, fine-tuned here from `timm/tf_efficientnet_lite0.in1k`; Apache-2.0 |
| `efficientnet_lite0_int8` | `efficientnet_lite0_fer2013_int8.onnx` (built) | Task 9 | EMOTIONS | as above | logits, no, crop, int8/ort | as above |
| `mobilefacenet` | `facial_expression_recognition_mobilefacenet_2022july.onnx` (4,791,892) | `https://huggingface.co/opencv/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx` | (angry, disgust, fear, happy, neutral, sad, surprise) | 112, rgb, nchw, 1/255, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), linear | set in Task 3 Step 7, yes, five_point, fp32/ort | RAF-DB 7; Apache-2.0 (RAF-DB is research-only) |
| `mobilefacenet_int8` | `facial_expression_recognition_mobilefacenet_2022july_int8.onnx` (1,364,007) | same repo, `_int8` file | as above | as above | as above, int8; runtime `opencv` if ORT refuses it (Task 3 Step 7) | as above |
| `hsemotion_b0` | `enet_b0_8_best_vgaf.onnx` (16,039,595) | `https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx` | (angry, contempt, disgust, fear, happy, neutral, sad, surprise) | 224, rgb, nchw, 1/255, ImageNet mean/std, linear | logits, no, crop, fp32/ort | AffectNet 8; Apache-2.0 (AffectNet is research-only) |

| detector | file (bytes) | source | kind, landmarks, precision/runtime | licence |
|---|---|---|---|---|
| `yunet` | `face_detection_yunet_2023mar.onnx` (232,589) | `faces.MODEL_FILES["yunet"]` | yunet, yes, fp32/opencv | MIT |
| `yunet_int8` | `face_detection_yunet_2023mar_int8.onnx` (100,416) | `https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar_int8.onnx` | yunet, yes, int8/opencv | MIT |
| `mediapipe` | `blaze_face_short_range.tflite` (229,746) | `faces.MODEL_FILES["blazeface"]` | mediapipe, no, fp16/mediapipe | Apache-2.0 |
| `ultraface` | `version-RFB-320.onnx` (1,270,727) | `https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/master/models/onnx/version-RFB-320.onnx` | ultraface, no, fp32/ort | MIT |
| `retinaface` | `retinaface_mv1_0.25.onnx` (1,736,694) | `https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_mv1_0.25.onnx` | retinaface, yes, fp32/ort | MIT |
| `yoloface` | `yolov8n-face-lindevs.onnx` (12,250,955) | `https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx` | yoloface, yes, fp32/ort | MIT file; Ultralytics' AGPL-3.0 claim |

`PERSON`:
- `yolov8n_hailo_640`: `yolov8n.onnx`, from `py -m edgewatch models download-onnx`.
- `yolov8n_640` and `yolov8n_320`: built; `how` is `tpy scripts/export_yolov8n.py` (Task 12).

`SOURCES`:
- `mini_xception_hdf5`: `fer2013_mini_XCEPTION.102-0.66.hdf5` (872,856 bytes), from
  `https://raw.githubusercontent.com/oarriaga/face_classification/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5`.

- [ ] **Step 1: Write the failing tests**

```python
def test_every_classifier_spec_is_consistent():
    for s in CLASSIFIERS.values():
        assert set(s.labels) <= PROFILE_WORDS and len(set(s.labels)) == len(s.labels) in (7, 8)
        assert s.colour in ("grey", "grey3", "rgb") and s.layout in ("nchw", "nhwc")
        assert len(s.mean) == len(s.std) == (1 if s.colour == "grey" else 3)
        assert s.outputs in ("probs", "logits") and s.precision in ("fp32", "int8") and s.align in ("crop", "five_point")
        assert s.builtin in (None, "deepface", "ferplus")

def test_catalog_covers_the_design_candidates():
    assert {"deepface", "ferplus", "mini_xception", "mini_xception_int8", "ferplus_vgg13", "ferplus_vgg13_int8",
            "mobilenetv3_small", "mobilenetv3_small_int8", "efficientnet_lite0", "efficientnet_lite0_int8",
            "mobilefacenet", "mobilefacenet_int8", "hsemotion_b0"} <= set(CLASSIFIERS)
    assert set(DETECTORS) == {"yunet", "yunet_int8", "mediapipe", "ultraface", "retinaface", "yoloface"}
    assert set(PERSON) == {"yolov8n_hailo_640", "yolov8n_640", "yolov8n_320"}

def test_verify_accepts_the_right_file_and_deletes_a_wrong_one(tmp_path):
    p = tmp_path / "m.onnx"; p.write_bytes(b"abc")
    good = ModelFile("m.onnx", (), 3, hashlib.sha256(b"abc").hexdigest())
    assert verify(p, good) == good.sha256
    for bad in (dataclasses.replace(good, size=4), dataclasses.replace(good, sha256="0" * 64)):
        p.write_bytes(b"abc")
        with pytest.raises(ValueError):
            verify(p, bad)
        assert not p.exists()

def test_fetch_skips_a_verified_file_and_names_the_way_to_build_a_missing_one(tmp_path, monkeypatch):
    monkeypatch.setattr("edgewatch.models.download", lambda *a, **k: pytest.fail("downloaded"))
    (tmp_path / "m.onnx").write_bytes(b"abc")
    assert fetch(ModelFile("m.onnx", ("https://x",), 3, None), tmp_path) == tmp_path / "m.onnx"
    with pytest.raises(FileNotFoundError, match="scripts/port"):
        fetch(ModelFile("built.onnx", (), None, None, how="tpy scripts/port_mini_xception.py"), tmp_path)
```

- [ ] **Step 2: Run them and see them fail**
  - Run: `py -m pytest tests/test_vision_catalog.py -q`
  - Expected: FAIL, with `ModuleNotFoundError: edgewatch.emotion.catalog`.
- [ ] **Step 3: Implement `catalog.py`** with the tables above. `verify` checks the size when it is
  set and the sha256 when it is set. `fetch` mirrors `faces.install`'s mirror loop, and passes
  `expected_size=f.size` to `download`.
- [ ] **Step 4: Run the tests and see them pass**
  - Run: `py -m pytest tests/test_vision_catalog.py -q`
  - Expected: all pass.
- [ ] **Step 5: Add `emotion install --catalog`.**
  - A `store_true` flag on the `emotion` subparser.
  - In `cmd_emotion`, fetch every catalog file that has URLs into `models_dir`: `CLASSIFIERS`,
    `DETECTORS` and `SOURCES`. Print `name  MB  sha256` for each.
  - Built and copied files print their `how` line instead of failing.
  - Without `--catalog`, `install` also fetches `needed(ecfg)`.
- [ ] **Step 6: Fetch the files** (about 95 MB in all).
  - Run: `py -m edgewatch --config configs/emotion.yaml emotion install --catalog`
  - Expected: one line per file. Each size matches the table, and the built files print their `how`.
- [ ] **Step 7: Pin the digests.** Paste each printed sha256 into the catalog, with a comment saying
  "recorded 2026-11-… on <machine> from <url>". Rerun Step 6: every file reports "present" and
  verifies.
- [ ] **Step 8: Rerun the whole suite.**
  - Run: `py -m pytest -q`
  - Expected: everything passes, the same skips as before plus the new tests.
- [ ] **Step 9: Checkpoint.**
  - `git add src/edgewatch/emotion/catalog.py src/edgewatch/cli.py tests/test_vision_catalog.py`
  - Message: "vision bench: model catalog with verified downloads".

### Task 2: Five facial landmarks and five-point alignment

**Files:**
- Modify: `src/edgewatch/emotion/faces.py` (`Face`, `YuNetDetector.detect`; new helpers)
- Test: `tests/test_vision_faces.py`

**Interfaces:**
- Produces:
  - `Face.landmarks: tuple[tuple[float, float], ...] | None = None`. It holds 5 points, in this
    order: image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth
    corner. Existing callers are unaffected.
  - `order_landmarks(points) -> tuple[...]`: sorts the eye pair by x, keeps the nose third, and
    sorts the mouth pair by x.
  - `ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)`.
    This is the template from opencv_zoo's `facial_fer_model.py`.
  - `similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray`: a (2, 3)
    least-squares non-reflective similarity (Umeyama 1991, without the reflection branch). See the
    sketch below.
  - `align_five_point(img, landmarks, size: int = 112) -> np.ndarray`:
    `cv2.warpAffine(img, similarity_transform(pts, ARCFACE_112 * size / 112), (size, size))`.
- YuNet fills `landmarks` with `order_landmarks(f[4:14] / r)`.

```python
# Umeyama 1991, scale + rotation + translation, no reflection
mu_s, mu_d = src.mean(0), dst.mean(0); s0, d0 = src - mu_s, dst - mu_d
U, S, Vt = np.linalg.svd(d0.T @ s0 / len(src)); R = U @ Vt
if np.linalg.det(R) < 0: U[:, -1] *= -1; S[-1] *= -1; R = U @ Vt
scale = S.sum() / s0.var(0).sum(); t = mu_d - scale * R @ mu_s
M = np.hstack([scale * R, t[:, None]])
```

- [ ] **Step 1: Write the failing tests.**
  - `test_order_landmarks_sorts_each_pair_left_to_right`: input
    `[(70,50),(30,50),(50,70),(65,90),(35,90)]` gives `((30,50),(70,50),(50,70),(35,90),(65,90))`.
  - `test_similarity_transform_recovers_a_known_one`: build `dst` from `ARCFACE_112` by a 20°
    rotation, scale 2.5 and shift (7, −3), then check that `similarity_transform(ARCFACE_112, dst)`
    equals that matrix to within 1e-4.
  - `test_align_five_point_puts_the_eyes_on_the_template`:
    - draw two 3-px white dots on a black 300×300 image, at eye points obtained by mapping
      `ARCFACE_112` through a known similarity;
    - align with those five points;
    - the brightest pixels of the output's left and right halves are within 1.5 px of
      `ARCFACE_112[0]` and `ARCFACE_112[1]`.
  - `test_yunet_reports_five_ordered_landmarks`, `skipif` YuNet's model is missing:
    - take frame 30 of `handoff/assets/faces_test.mp4`;
    - the largest face has 5 landmarks;
    - the eyes' y is less than the mouth's y, and left x is less than right x for both pairs.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_faces.py -q`
  - Expected: FAIL (ImportError).
- [ ] **Step 3: Implement the helpers** in `faces.py`.
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_faces.py tests/test_emotion.py tests/test_emotion_fer.py -q`
  - Expected: all pass.
- [ ] **Step 5: Checkpoint.**
  - `git add src/edgewatch/emotion/faces.py tests/test_vision_faces.py`
  - Message: "emotion: five ordered landmarks and five-point alignment".

### Task 3: Spec-driven ONNX classifier, `backend: catalog`, the pipeline crop hook

**Files:**
- Create: `src/edgewatch/emotion/onnx_classifier.py`
- Modify:
  - `src/edgewatch/emotion/classifier.py`: `make_classifier` gains `backend == "catalog"`;
  - `src/edgewatch/emotion/pipeline.py:146`: the crop line;
  - `docs/EMOTION.md`: a new section, "Other emotion models (catalog)".
- Test: `tests/test_vision_classifier.py`

**Interfaces:**
- Consumes:
  - `ClassifierSpec`, `CLASSIFIERS` and `fetch` from Task 1;
  - `Face`, `face_crop` and `align_five_point` from Task 2;
  - `ort_session`, `EmotionModel` and `FerPlusModel` from `classifier.py`.
- Produces:
  - `preprocess_spec(spec, crops: list[np.ndarray]) -> np.ndarray`:
    - a float32 array, `(n, C, S, S)` for nchw or `(n, S, S, C)` for nhwc;
    - colour: `grey` is BGR→GRAY with C=1; `grey3` is BGR→GRAY repeated to C=3; `rgb` is BGR→RGB;
    - then resize to `size_px` with the spec's interpolation;
    - then `x*scale`, then `(x-mean)/std`.
  - `SpecClassifier(spec, models_dir: Path, threads: int = 1)`:
    - attributes `name` (the spec title plus " (onnx)"), `labels`, `load_s` and `spec`;
    - `predict(crops) -> np.ndarray` returns `(n, len(labels))` with rows summing to 1: softmax for
      `logits`, renormalised for `probs`, and one face per `run` when `batch1`;
    - `crop(img, face) -> np.ndarray` exists only when `spec.align == "five_point"`. It returns
      `align_five_point(img, face.landmarks, spec.size_px)` when landmarks are known, and falls back
      to `face_crop(img, face, 0, True)` otherwise.
  - `classifier_for(key: str, models_dir: Path, threads: int = 1)`: builtins return
    `EmotionModel` or `FerPlusModel`; everything else is a `SpecClassifier`.
  - `make_classifier(ecfg, models_dir, root)`: `backend: catalog` with `model: <key>` calls
    `classifier_for(ecfg["model"], Path(models_dir), ecfg.get("threads", 1))`. An unknown key raises
    `ValueError` listing the catalog's keys.
  - The pipeline, in `step()`: when `getattr(self.model, "crop", None)` returns a function, call it
    per face; otherwise call `face_crop(img, f, self.expand, self.align)` as now.

- [ ] **Step 1: Write the failing tests.** The stand-in graphs are built like `mean_model` in
  `tests/test_emotion_fer.py`: logits = mean(input) × [0..k−1].
  - `test_preprocess_spec_shapes_and_ranges`:
    - parametrize over every non-builtin spec, with crops of `(96,96,3)` and `(8,8,3)`;
    - check the shape matches the layout and channels, and every value is finite;
    - for `ferplus_vgg13`, check `x.max() <= 255`.
  - `test_spec_classifier_softmaxes_logits_and_renormalises_probs`: the same stand-in under
    `outputs="logits"` gives the softmax of the hand-computed logits. With a `Softmax` node appended
    and `outputs="probs"`, rows still sum to 1.
  - `test_batch1_graph_is_fed_one_face_at_a_time`: a stand-in with input shape `[1, 1, 64, 64]` and 3
    crops returns shape `(3, k)` without an ORT error.
  - `test_tiny_and_thin_crops_still_answer`: crops `(8,8,3)` and `(2,300,3)` give finite rows that
    sum to 1.
  - `test_five_point_spec_aligns_with_landmarks_and_falls_back_without`:
    - `crop()` on a face with landmarks gives shape `(112,112,3)`;
    - without landmarks, the shape equals the box's `(h, w, 3)`;
    - an `align="crop"` spec has no `crop` attribute.
  - `test_make_classifier_catalog_backend`: a stand-in written to the catalog file name in `tmp_path`
    gives a `SpecClassifier`. An unknown key raises `ValueError`. A missing file raises
    `FileNotFoundError` with the spec's `how`, or "emotion install --catalog".
  - `test_pipeline_uses_the_classifiers_own_crop`:
    - reuse `FakeCamera` / `FakeDetector` from `tests/test_emotion.py`;
    - a fake classifier records its `crop` calls;
    - it is called once per classified face.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_classifier.py -q`
  - Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `onnx_classifier.py` and the two small changes.** Use `interpolation`
  mapped to `cv2.INTER_AREA`, `INTER_LINEAR` or `INTER_CUBIC`. Read the input name from the
  session.
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_classifier.py tests/test_emotion.py tests/test_emotion_fer.py -q`
  - Expected: all pass.
- [ ] **Step 5: Write the `docs/EMOTION.md` section.** Cover `emotion.backend: catalog`,
  `emotion.model: <key>`, `emotion install --catalog`, and the table of keys with their training data
  and licences.
- [ ] **Step 6: Run the whole suite.**
  - Run: `py -m pytest -q`
  - Expected: all pass.
- [ ] **Step 7: Settle the unknown output kinds on the real files.**
  - Load `mobilefacenet`, `mobilefacenet_int8`, `hsemotion_b0` and `ferplus_vgg13` with an
    `ort_session`, and feed 5 random inputs in the spec's range.
  - Rows that are all ≥ 0 and sum to 1 ± 1e-3 mean `"probs"`; anything else means `"logits"`. Set
    each spec to match, with a comment giving the evidence.
  - If ORT refuses `mobilefacenet_int8`, set `runtime="opencv"` and run it through `cv2.dnn`
    (`readNetFromONNX`, `setInput(blob)`, `forward()`) inside `SpecClassifier`.
- [ ] **Step 8: Checkpoint.**
  - `git add` the files above.
  - Message: "emotion: catalog classifiers through one ONNX wrapper; aligned crops for MobileFaceNet".

### Task 4: ONNX face detectors (UltraFace, RetinaFace, YOLOv8n-face) and YuNet int8

**Files:**
- Create: `src/edgewatch/emotion/onnx_faces.py`
- Modify:
  - `src/edgewatch/emotion/faces.py`: `make_detector` gains the new kinds and an `emotion.yunet_model`
    key; YuNet and MediaPipe gain `input_scale`;
  - `docs/EMOTION.md`: the detector rows.
- Test: `tests/test_vision_faces.py`

**Interfaces:**
- Consumes:
  - `Face` and `order_landmarks` from Task 2;
  - `DETECTORS` from Task 1;
  - `nms_numpy` from `perception/nms.py`;
  - `letterbox` and `unletterbox` from `perception/base.py`;
  - `ort_session` from `classifier.py`.
- Produces, every detector having `name`, `detect(img) -> list[Face]` and
  `input_scale(h: int, w: int) -> float` (the x-scale of the image the model reads):
  - `retinaface_priors(height, width, min_sizes=((16, 32), (64, 128), (256, 512)), steps=(8, 16, 32)) -> np.ndarray`:
    - shape `(N, 4)`, rows `[cx, cy, w, h]`, normalised;
    - loop order: per step k, then the rows `i` and columns `j` of
      `ceil(height/step) × ceil(width/step)`, then per min size;
    - each row is `cx = (j+0.5)*step/width`, `cy = (i+0.5)*step/height`, `w = m/width`,
      `h = m/height`.
  - `decode_retinaface(loc, landm, priors, width, height, variance=(0.1, 0.2)) -> tuple[np.ndarray, np.ndarray]`:
    - returns boxes as xyxy pixels, and landmarks of shape `(N, 5, 2)` in pixels;
    - centre = `p[:, :2] + l[:, :2]*v0*p[:, 2:]`, size = `p[:, 2:]*exp(l[:, 2:]*v1)`;
    - landmark k = `p[:, :2] + landm[:, 2k:2k+2]*v0*p[:, 2:]`.
  - `UltraFaceDetector(path, score_threshold=0.7, nms_threshold=0.3, threads=2)`:
    - preprocessing: BGR→RGB, resize to 320×240, `(x−127)/128`, NCHW;
    - the outputs are `scores (1,N,2)` and `boxes (1,N,4)`, normalised corners;
    - keep rows with score[:, 1] above the threshold, apply NMS, then scale x by the frame width and y
      by the frame height;
    - `input_scale` is `320/w`;
    - no landmarks.
  - `RetinaFaceDetector(path, score_threshold=0.6, nms_threshold=0.4, max_side=640, threads=2)`:
    - preprocessing: resize to `max_side`, BGR float32 minus `(104, 117, 123)`, NCHW;
    - the outputs are `loc, conf, landm`, with `conf` already softmaxed by the exported graph
      (checked in Step 6);
    - faces carry `eyes` and `landmarks`.
  - `YoloFaceDetector(path, score_threshold=0.5, nms_threshold=0.45, max_side=640, threads=2)`:
    - preprocessing: letterbox to the model's fixed input (or, if the input is dynamic, to `max_side`
      rounded up to a multiple of 32), RGB/255, NCHW;
    - the output is `(1, 5 or 20, N)`: `cx, cy, w, h, score`, then `(x, y, conf)` × 5 when there
      are 20 channels;
    - unletterbox the boxes, and map the keypoints with the same scale and pad;
    - `decode_yoloface(out, scale, pad, src_w, src_h, score_threshold, nms_threshold) -> list[Face]`
      is exposed for tests.
  - `make_detector(ecfg, models_dir)` gains kinds `ultraface`, `retinaface` and `yoloface`:
    - keys: `score_threshold` and `nms_threshold` (defaults as above), `detect_max_side`, and
      `detector_threads` (default 2);
    - `yunet` reads `ecfg.get("yunet_model", "face_detection_yunet_2023mar.onnx")`;
    - a missing file raises `FileNotFoundError` naming `emotion install --catalog`.
- Fixed-input detectors ignore `detect_max_side`: UltraFace reads 320×240 and YOLO-face its native
  input. The report shows them at that size only.

- [ ] **Step 1: Write the failing tests.** Stand-in graphs return constant tensors as
  `Constant + 0·ReduceMean(input)`, so the input is consumed.
  - `test_retinaface_priors_count_and_first_row`: at 640×640, `len == (80*80 + 40*40 + 20*20) * 2 == 16800`,
    and row 0 is close to `[0.00625, 0.00625, 0.025, 0.025]`.
  - `test_decode_retinaface_zero_offsets_return_the_priors`: zero `loc` gives boxes equal to the
    priors' boxes in pixels, and zero `landm` puts all 5 points at the prior centres.
  - `test_ultraface_maps_normalised_boxes_to_the_frame`:
    - scores `[[0.1,0.9],[0.9,0.1]]` and boxes `[[0.25,0.25,0.5,0.5],[0,0,0.1,0.1]]`;
    - on a 1280×720 frame this gives exactly one `Face` with `box == (320, 180, 320, 180)`.
  - `test_yoloface_keypoints_follow_their_box`:
    - letterbox a 1280×720 source into 640×640;
    - one detection, with all five keypoints at its box centre, gives a `Face` whose 5 landmarks all
      lie at the centre of its returned box (±1 px);
    - 5-channel output gives `landmarks is None`.
  - `test_make_detector_new_kinds_need_their_files`: an empty `tmp_path` raises `FileNotFoundError`
    matching "install --catalog".
  - `test_real_onnx_face_detectors_find_the_test_face`, `skipif` the files are missing:
    - on frame 30 of `handoff/assets/faces_test.mp4`, each of `ultraface`, `retinaface` and
      `yoloface` finds at least one face inside the frame;
    - RetinaFace's raw `conf` rows sum to 1 ± 1e-3.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_faces.py -q`
  - Expected: FAIL (ImportError).
- [ ] **Step 3: Implement `onnx_faces.py`, `input_scale` and the `make_detector` branches.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_faces.py tests/test_emotion.py -q`
  - Expected: all pass.
- [ ] **Step 5: Add the detector rows to `docs/EMOTION.md`.** Give the kinds, their defaults,
  whether each provides landmarks, and the licences, including YOLO-face's AGPL claim.
- [ ] **Step 6: Check against the real files** (installed in Task 1).
  - Run: `py -m pytest tests/test_vision_faces.py -q -k real`
  - Expected: PASS. If RetinaFace's `conf` does not sum to 1, apply softmax in the decoder, and say so
    in a comment.
- [ ] **Step 7: Checkpoint.**
  - `git add` the files above.
  - Message: "emotion: UltraFace, RetinaFace and YOLOv8n-face detectors; YuNet int8".

### Task 5: FER2013 and FER+ preparation

**Files:**
- Create: `src/edgewatch/bench/vision_data.py`
- Test: `tests/test_vision_data.py`

**Interfaces:**
- Consumes: `edgewatch.models.download`, and `FERPLUS_LABELS` / `EMOTIONS`.
- Produces:
  - Constants:
    - `FER_URL = "https://huggingface.co/datasets/DerrickUnleashed/FER-2013/resolve/main/fer2013.tar.gz"`,
      `FER_SIZE = 96_433_867`;
    - `FER_MEMBER = "fer2013/fer2013.csv"`, `FER_CSV_MD5 = "f8428a1edbd21e88f42c73edd2a14f95"`;
    - `FERPLUS_URL = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"`,
      `FERPLUS_SIZE = 1_602_762`.
  - `read_fer2013_csv(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: pixels `uint8 (N,48,48)`,
    labels `int8 (N,)` in `EMOTIONS` order, and usage `str (N,)`. The header is
    `emotion,pixels,Usage`.
  - `read_ferplus_csv(path) -> tuple[np.ndarray, np.ndarray]`: usage `(N,)` and votes
    `float32 (N, 10)`. The columns are `Usage, Image name`, then neutral, happiness, surprise,
    sadness, anger, disgust, fear, contempt, unknown and NF.
  - `ferplus_majority(votes) -> np.ndarray`: `int8`, with an index into `FERPLUS_LABELS` or −1 for a
    dropped row. It follows FERPlus `_process_data` in `majority` mode:

```python
v = votes.astype(np.float64).copy(); v[v < 1.0 + 1e-9] = 0.0     # drop single votes
total, top, peak = v.sum(1), v.argmax(1), v.max(1)
label = np.where(peak > 0.5 * total, top, 8)                      # 8 = unknown
return np.where(label < 8, label, -1).astype(np.int8)             # unknown (8) and NF (9) dropped
```

  - `align_rows(fer_usage, ferplus_usage) -> None`. It raises `ValueError` naming the first differing
    row, or the length mismatch.
  - `prepare_fer(data_dir: Path) -> Path`:
    - download both files into `data_dir/raw/`;
    - read only `FER_MEMBER` from the tar (`tarfile.extractfile`, never `extractall`);
    - check its MD5 and align the rows;
    - write `data_dir/fer2013.npz` with `pixels`, `fer_label`, `usage` and `ferplus_label`;
    - print the split counts and how many PrivateTest rows FER+ keeps.
  - `FerData`: a dataclass of those arrays. `load_fer(npz) -> FerData`, and
    `FerData.rows(split: str) -> np.ndarray` (indices).

- [ ] **Step 1: Write the failing tests.**
  - `test_read_fer2013_csv_parses_pixels_labels_and_usage`: a 3-row CSV written in the test.
  - `test_ferplus_majority_follows_the_ferplus_repo`: each vote row gives the label shown.

    | votes | label |
    |---|---|
    | `[6,2,2,0,0,0,0,0,0,0]` | 0 |
    | `[5,5,0,0,0,0,0,0,0,0]` | −1 (a tie is not a majority) |
    | `[3,1,1,1,1,1,1,1,0,0]` | 0 (single votes dropped) |
    | `[0]*9 + [10]` | −1 (not a face) |
    | `[0]*8 + [10, 0]` | −1 (unknown) |
    | `[0]*10` | −1 |
    | `[0,0,0,0,0,0,0,6,2,2]` | 7 (contempt) |

  - `test_align_rows_refuses_shifted_files`: usage arrays that differ at row 2 raise `ValueError`
    matching "row 2".
  - `test_prepare_fer_end_to_end_on_tiny_files`:
    - monkeypatch `download` to copy fixtures built in the test: a `.tar.gz` holding a 4-row
      `fer2013/fer2013.csv`, and a 4-row FER+ CSV;
    - monkeypatch `FER_CSV_MD5` to the fixture's MD5;
    - the written `.npz` arrays equal the expected values.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_data.py -q`
  - Expected: FAIL (ImportError).
- [ ] **Step 3: Implement the FER part of `vision_data.py`.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_data.py -q`
  - Expected: all pass.
- [ ] **Step 5: Run it on the real data** (a 96 MB download).
  - Run: `py -c "from pathlib import Path; from edgewatch.bench.vision_data import prepare_fer; prepare_fer(Path('data/vision_bench'))"`
  - Expected: Training 28709, PublicTest 3589, PrivateTest 3589, and "FER+ keeps 3153 PrivateTest
    rows". If the count isn't 3153, stop: re-read the research note's alignment caveats before going
    on.
- [ ] **Step 6: Checkpoint.**
  - `git add src/edgewatch/bench/vision_data.py tests/test_vision_data.py`
  - Message: "vision bench: FER2013 + FER+ preparation".

### Task 6: Classification metrics and the two label sets

**Files:**
- Create: `src/edgewatch/bench/vision_metrics.py`
- Test: `tests/test_vision_metrics.py`

**Interfaces:**
- Consumes: `FerData` from Task 5, and `EMOTIONS` / `FERPLUS_LABELS`.
- Produces:
  - `to_label_set(probs, model_labels, target) -> np.ndarray`. It reorders the columns into `target`,
    drops extra model labels such as contempt, and renormalises the rows. A target label the model
    lacks raises `ValueError`.
  - `classification_metrics(y, probs, labels, bins: int = 15) -> dict` with these keys:
    - `n`, `accuracy`;
    - `macro_f1`, over classes with support > 0;
    - `per_class_recall`, a `{label: float | None}` dict;
    - `confusion`, as a list of lists with true labels as rows;
    - `mean_top_p`;
    - `mean_norm_entropy`: the entropy divided by `ln K`;
    - `ece`: equal-width bins on the top probability.
  - `score_fer2013(probs, model_labels, data, rows) -> dict`: targets `EMOTIONS`.
  - `score_ferplus(probs, model_labels, data, rows) -> dict`:
    - uses the rows with `ferplus_label >= 0`;
    - 8-label models target `FERPLUS_LABELS`;
    - 7-label models drop the FER+ contempt rows and target `EMOTIONS`, mapping each FER+ index to its
      word and then to its `EMOTIONS` index.

- [ ] **Step 1: Write the failing tests.**
  - `test_to_label_set_reorders_and_drops_contempt`: HSEmotion's 8 labels go to `EMOTIONS`; rows
    sum to 1 and the column order is right.
  - `test_to_label_set_refuses_a_missing_class`
  - `test_metrics_on_a_hand_checked_example`:
    - `y=[0,0,1,1]` with probs `[[.9,.1],[.6,.4],[.3,.7],[.8,.2]]`;
    - accuracy 0.75, confusion `[[2,0],[1,1]]`, macro-F1 `(0.8 + 2/3)/2`, mean_top_p 0.75, ece 0.4.
  - `test_norm_entropy_is_zero_for_one_hot_and_one_for_uniform`
  - `test_ferplus_scoring_of_a_7_class_model_skips_contempt_rows`
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_metrics.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement the classification part of `vision_metrics.py`.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_metrics.py -q`
  - Expected: all pass.
- [ ] **Step 5: Checkpoint.**
  - `git add` both files.
  - Message: "vision bench: classification metrics on FER2013 and FER+ labels".

### Task 7: Mini-Xception, ported to ONNX and checked against NumPy

**Files:**
- Create:
  - `src/edgewatch/emotion/mini_xception.py`: the NumPy reference, with no Keras or torch;
  - `scripts/port_mini_xception.py`, which runs in `.venv-torch`;
  - `scripts/requirements-torch.txt`.
- Test: `tests/test_mini_xception.py`

**Interfaces:**
- Consumes: `SOURCES["mini_xception_hdf5"]`, fetched in Task 1.
- Produces:
  - `maxpool_same_3x3_s2(x)`: input `(n,h,w,c)`, output `(n, ceil(h/2), ceil(w/2), c)`. It pads only
    the bottom and right, with −inf, as Keras `padding="same"` does.
  - `forward(weights: dict[str, np.ndarray], x) -> np.ndarray`: `x` is `(n,64,64,1)` float32 in
    [−1, 1]; the output is `(n,7)` probabilities.
  - The weights `.npz` (`models/emotion/mini_xception.weights.npz`):
    - keys are `"<keras layer>/<param>"`, for example `conv2d_1/kernel`,
      `separable_conv2d_1/depthwise_kernel`, `batch_normalization_1/moving_variance`;
    - plus `"<bn layer>/epsilon"` scalars read from the layer config;
    - plus `layers.json`, the ordered layer names.
  - `scripts/port_mini_xception.py --hdf5 models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5 --out models/emotion/mini_xception.onnx`
    writes:
    - the ONNX file: input `input` `(n,1,64,64)`, output `probs` `(n,7)`, opset 17,
      `ir_version` 10;
    - the weights `.npz`;
    - the parity line `max|dp| <value> over 64 inputs`, exiting 1 if it is above 1e-4;
    - the parameter count, which should be about 58k.
- **The architecture** (oarriaga `mini_XCEPTION`): check it against the HDF5's embedded
  `model_config` before porting.
  - **Base:** 2× [Conv2D(8, 3×3, valid, no bias) → BN → ReLU].
  - **Modules, for 16, 32, 64 and 128 filters:**
    - residual = Conv2D(1×1, stride 2, same, no bias) → BN;
    - main = SepConv(3×3, same, no bias) → BN → ReLU → SepConv(3×3, same, no bias) → BN →
      MaxPool(3×3, stride 2, same);
    - then `add`.
  - **Head:** Conv2D(7, 3×3, same, with bias) → GlobalAveragePooling → softmax.
  - **Kernel layouts:** Keras kernels are HWIO; depthwise kernels are `(h,w,in,1)`; pointwise
    kernels are `(1,1,in,out)`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_maxpool_same_pads_only_bottom_and_right():
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)
    assert maxpool_same_3x3_s2(x)[0, :, :, 0].tolist() == [[10, 11], [14, 15]]   # symmetric padding would give [[5,7],[13,15]]
```

  - `test_forward_on_tiny_random_weights_returns_probabilities`: a helper in the test builds
    random weights of the right shapes; the output has shape `(2,7)`, every value is finite, and rows
    sum to 1.
  - `test_ported_onnx_matches_numpy`, `skipif` `mini_xception.onnx` or the weights `.npz` is
    missing: ORT and `forward` agree on 16 random inputs to `max|Δ| <= 1e-4`.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_mini_xception.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement `mini_xception.py`.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_mini_xception.py -q`
  - Expected: 2 pass, 1 skipped.
- [ ] **Step 5: Set up `.venv-torch`.**
  - `scripts/requirements-torch.txt` lists `torchvision`, `timm>=1.0`, `h5py`, `numpy`, `onnx`,
    `onnxruntime` and `ultralytics`.
  - Run: `tpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`, then
    `tpy -m pip install -r scripts/requirements-torch.txt`.
  - Expected: `tpy -c "import torch, torchvision, timm, h5py, onnx, onnxruntime"` exits 0.
- [ ] **Step 6: Write `scripts/port_mini_xception.py`.**
  - Read `model_config` and the weights with h5py.
  - Print the layer list, and stop if it differs from the architecture above.
  - Build the torch module: BN `eps` from the config; MaxPool via `F.pad(x, (0,1,0,1), value=-inf)`
    then `max_pool2d(3, 2)`; separable conv = depthwise conv with `groups=in`, then a 1×1 conv.
  - Export to ONNX, then check parity against `edgewatch.emotion.mini_xception.forward`, with
    `PYTHONPATH=src`.
- [ ] **Step 7: Run the port.**
  - Run: `tpy scripts/port_mini_xception.py --hdf5 models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5 --out models/emotion/mini_xception.onnx`
  - Expected: `max|dp|` ≤ 1e-4 and about 58k parameters.
  - Then run: `py -m pytest tests/test_mini_xception.py -q`
  - Expected: 3 pass.
- [ ] **Step 8: Checkpoint.**
  - `git add` the files above.
  - Message: "vision bench: Mini-Xception ported to ONNX, checked against NumPy".

### Task 8: Fine-tune MobileNetV3-Small and EfficientNet-Lite0 on FER2013

**Files:**
- Create: `scripts/train_fer_cnn.py`, which runs in `.venv-torch`.

**Interfaces:**
- Consumes: `data/vision_bench/fer2013.npz` from Task 5, and the catalog file names from Task 1.
- Produces:
  - `models/emotion/mobilenetv3_small_fer2013.onnx` and `models/emotion/efficientnet_lite0_fer2013.onnx`;
  - each has input `input` `(n,3,112,112)` (grey repeated to 3 channels), output `logits` `(n,7)` in
    `EMOTIONS` order, opset 17 and `ir_version` 10;
  - each has a sidecar `.json` recording `{arch, size_px, epochs, minutes, best_publictest_acc, seed, torch, torchvision, timm}`.
- **Arguments and their pinned defaults:**
  - `--arch {mobilenetv3_small, efficientnet_lite0}`, `--data`, `--out`;
  - `--size 112`, `--batch 128`, `--lr 1e-3`, `--weight-decay 0.05`, `--label-smoothing 0.1`;
  - `--max-minutes 90`, `--threads 4`, `--seed 0`, `--smoke`.
- **Models:**
  - torchvision `mobilenet_v3_small(weights="IMAGENET1K_V1")`, with `classifier[3]` replaced by
    `Linear(1024, 7)`;
  - timm `create_model("tf_efficientnet_lite0.in1k", pretrained=True, num_classes=7)`.
- **Augmentation:** `RandomResizedCrop(size, scale=(0.8, 1.0))`, a horizontal flip, and ±10°
  rotation.
- **Normalisation:** ImageNet mean and std for MobileNetV3; mean = std = 0.5 for EfficientNet-Lite0.
- **Schedule:**
  - AdamW, with cosine decay over the planned epochs.
  - The planned epochs = `min(30, max(1, floor(max_minutes / first_epoch_minutes)))`.
  - Keep the state with the best PublicTest accuracy.
  - **Never read PrivateTest.**
  - If one epoch takes more than `max_minutes / 3`, stop and tell the operator to rerun with
    `--size 96`, the design's fallback. If that happens, record it in the sidecar and in the catalog
    spec's `size_px`.

- [ ] **Step 1: Write the script.**
- [ ] **Step 2: Run a smoke test** (1 epoch, 4 batches, 64 px, written under `runs/`).
  - Run: `tpy scripts/train_fer_cnn.py --arch mobilenetv3_small --smoke --out runs/smoke_mnv3.onnx`,
    then the same for `efficientnet_lite0`.
  - Expected: both write an ONNX file and its sidecar.
  - Then run: `py -c "import onnxruntime as o; s=o.InferenceSession('runs/smoke_mnv3.onnx'); print(s.get_inputs()[0].shape, s.get_outputs()[0].shape)"`
  - Expected: `['n', 3, 64, 64] ['n', 7]`.
- [ ] **Step 3: Ask the user for the go-ahead.** This is about 3 h of CPU and must run on AC power.
  When they agree, run both trainings one after the other with `--max-minutes 90`.
  - Expected: two `.onnx` files and their sidecars. The PublicTest accuracy should be somewhere
    around 0.60–0.70; investigate if it is below 0.5.
- [ ] **Step 4: Checkpoint.**
  - `git add scripts/train_fer_cnn.py` (the models stay out of git).
  - Message: "vision bench: fine-tuning script for MobileNetV3-Small and EfficientNet-Lite0".

### Task 9: Static int8 copies of Mini-Xception, MobileNetV3-Small and EfficientNet-Lite0

**Files:**
- Create: `src/edgewatch/emotion/quantize.py`
- Test: `tests/test_vision_quantize.py`

**Interfaces:**
- Consumes:
  - `preprocess_spec` and `SpecClassifier` from Task 3;
  - `FerData` from Task 5;
  - `CLASSIFIERS` from Task 1.
- Produces:
  - `calibration_faces(data, n: int = 200, seed: int = 0) -> np.ndarray`: `(n,48,48)` uint8, chosen
    with `default_rng(seed).choice(data.rows("Training"), n, replace=False)`.
  - `quantize_int8(spec, src: Path, dst: Path, faces: np.ndarray) -> Path`:
    - preprocess the faces (grey to BGR, then `preprocess_spec`), one face per calibration row;
    - run `quant_pre_process(src, tmp)`;
    - then `quantize_static(tmp, dst, reader, quant_format=QuantFormat.QDQ, per_channel=True)`, with
      ORT's default int8 types.
  - `py -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz --models-dir models/emotion`
    builds the three `_int8` files named in the catalog, and skips any whose float source is missing,
    with its `how`.

- [ ] **Step 1: Write the failing tests.**
  - `test_calibration_faces_come_from_training_rows_only`: a synthetic `FerData` whose Training rows
    are all 1s and other rows all 0s gives an all-1 result.
  - `test_quantize_int8_produces_a_qdq_graph_that_still_answers`:
    - a stand-in float graph `Conv(1→4, 3×3) → Relu → GlobalAveragePool → Flatten → MatMul(4→7)`
      on `(n,1,64,64)`;
    - quantize it with 16 synthetic faces;
    - the output graph has `QuantizeLinear` / `DequantizeLinear` nodes;
    - a `SpecClassifier` built from `dataclasses.replace(CLASSIFIERS["mini_xception"], ...)` that
      points at the result returns rows within 0.1 of the float graph's.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_quantize.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement `quantize.py`.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_quantize.py -q`
  - Expected: all pass.
- [ ] **Step 5: Build the real int8 files.**
  - Run: `py -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz --models-dir models/emotion`
  - Expected: the three `_int8.onnx` files are written, each about a quarter of its float file's
    size.
- [ ] **Step 6: Checkpoint.**
  - `git add` both files.
  - Message: "vision bench: static int8 for the models without an int8 file".

### Task 10: Speed and memory, one fresh process per model

**Files:**
- Create: `src/edgewatch/bench/vision_speed.py`, `src/edgewatch/bench/vision_worker.py`
- Test: `tests/test_vision_speed.py`

**Interfaces:**
- Consumes:
  - `classifier_for` (Task 3);
  - `make_detector` with the new kinds (Task 4);
  - `OrtDetector` from `perception/ort_detector.py`;
  - `CLASSIFIERS`, `DETECTORS` and `PERSON`.
- Produces:
  - `time_calls(fn, warmup=20, min_runs=200, min_seconds=5.0, max_seconds=60.0, clock=time.perf_counter) -> dict`:
    - returns `{n, p50_ms, p95_ms, mean_ms}`, with the warm-up excluded;
    - stops when `(n >= min_runs and elapsed >= min_seconds) or elapsed >= max_seconds`.
  - `rss_mb() -> float`.
  - `peak_rss_mb() -> float | None`: Windows `memory_info().peak_wset`; Linux
    `resource.getrusage(RUSAGE_SELF).ru_maxrss` (KiB); macOS the same call, in bytes.
  - `count_params(path: Path) -> int | None`: the sum of the ONNX initializers' sizes, or `None` for
    a non-ONNX file.
  - The worker, `py -m edgewatch.bench.vision_worker '<job json>'`:
    - the job is
      `{"what": "classifier"|"detector"|"person"|"onnx", "key": str, "path": str|null, "threads": int|null, "models_dir": str, "yolo_dir": str, "input_npy": str|null, "max_side": int|null, "timing": {...}}`;
    - it prints one JSON line:
      `{"what", "key", "threads", "max_side", "load_s", "rss_import_mb", "rss_load_mb", "rss_peak_mb", "latency", "infer_latency", "error"}`;
    - `infer_latency` is set for `person` and `onnx` jobs, and times `session.run` alone;
    - `what: "onnx"` times a raw ONNX file on a random input of its input shape. This is used by the
      tests, and by the Pi anchor timing.
  - `measure(job: dict, timeout_s: float = 600) -> dict`:
    - runs `[sys.executable, "-m", "edgewatch.bench.vision_worker", json.dumps(job)]`;
    - returns the last JSON line;
    - on a non-zero exit it returns `{"error": <stderr tail>}`.
  - `detector_ecfg(key: str, max_side: int | None, threads: int | None) -> dict`: the emotion config
    that `make_detector` needs for a `DETECTORS` key:
    - `detector` is the spec's `kind`;
    - `yunet_model` is the spec's file name, for the YuNet kinds;
    - `detect_max_side` is `max_side`, and `detector_threads` is `threads`.

    The worker and the detectors phase both use it.
  - **Threads:**
    - ORT models set session threads;
    - YuNet uses `cv2.setNumThreads(threads)`;
    - MediaPipe runs once with `threads: null`, and the report says "not settable".

- [ ] **Step 1: Write the failing tests.**
  - `test_time_calls_stops_after_both_minimums`: with a fake clock where each call advances 0.01 s,
    `warmup=0`, `min_runs=200` and `min_seconds=1` give `n == 200`; `min_seconds=5` gives
    `n == 500`.
  - `test_time_calls_gives_up_on_a_slow_model`: when each call advances 2.0 s, `max_seconds=10` gives
    `n == 5`.
  - `test_worker_times_a_stand_in_onnx_in_a_fresh_process`:
    - a real subprocess running a tiny ONNX graph;
    - timing `{warmup: 1, min_runs: 5, min_seconds: 0, max_seconds: 5}`;
    - the result has `load_s > 0`, `rss_load_mb > 0`, `latency.n >= 5` and no `error`.
  - `test_peak_rss_is_at_least_current_rss`, skipped where `peak_rss_mb()` returns None.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_speed.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement both modules.**
  - Classifiers take the input from `input_npy`, a BGR face crop, and time `predict([crop])`.
  - Detectors read a 640×480 BGR frame and time `detect(frame)`.
  - Person jobs time both the whole `OrtDetector.detect` and its `session.run` part.
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_speed.py -q`
  - Expected: all pass.
- [ ] **Step 5: Checkpoint.**
  - `git add` the three files.
  - Message: "vision bench: latency and memory, one process per model".

### Task 11: WIDER FACE validation and detector accuracy by face size

**Files:**
- Modify:
  - `src/edgewatch/bench/vision_data.py`: the WIDER part;
  - `src/edgewatch/bench/vision_metrics.py`: matching, bins and face widths.
- Test: `tests/test_vision_data.py`, `tests/test_vision_metrics.py`

**Interfaces:**
- Consumes: the detectors from Task 4, through `make_detector`, with `input_scale`.
- Produces:
  - Constants:
    - `WIDER_VAL_URL = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip"`
      (362,752,168 bytes, sha256 `f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a`);
    - `WIDER_SPLIT_URL = ".../data/wider_face_split.zip"` (3,591,642 bytes, sha256
      `c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c`).
  - `prepare_wider(data_dir) -> Path`:
    - writes `data_dir/wider/` with `WIDER_val/images/...` and
      `wider_face_split/wider_face_val_bbx_gt.txt`;
    - extracts only those members, and raises `ValueError` for any member path that resolves outside
      the target folder.
  - `WiderImage(path: str, boxes: np.ndarray, invalid: np.ndarray)`: boxes are `(k,4)` xywh and
    `invalid` is `(k,)` bool. `read_wider_gt(path) -> list[WiderImage]` handles an image with 0
    faces, which is followed by one all-zero line.
  - `iou_matrix(a_xyxy, b_xyxy) -> np.ndarray`.
  - `match_faces(pred_xyxy, scores, gt_xyxy, gt_invalid, iou_threshold=0.5) -> tuple[np.ndarray, int]`:
    - returns which valid ground-truth faces were hit, and the number of false positives;
    - matching is greedy in descending score;
    - a prediction whose best unmatched match is an invalid face is ignored, not counted as a false
      positive.
  - `WIDTH_BINS = (0, 16, 32, 64, 128, inf)`, with labels `"<16"`, `"16-32"`, `"32-64"`, `"64-128"`
    and `"128+"`. `recall_by_width(widths_px, hits) -> dict[str, dict]` gives `{n, recall}` per bin.
  - `evaluate_detector(detector, images_dir, gt, limit=None) -> dict`:
    - returns `{images, faces, bins, fp_per_image, ms_p50}`;
    - widths are converted to the pixels the detector read, with
      `gt_w * detector.input_scale(h, w)`.
  - `face_width_px(distance_m, hfov_deg, image_w_px, face_w_m=0.15) -> float`: equals
    `image_w_px / (2*tan(radians(hfov)/2)) * face_w_m / distance_m`.
  - `face_width_table(distances=(0.5, 1.0, 2.0), hfovs=(70, 110), widths=(640, 320)) -> list[dict]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_read_wider_gt_handles_an_image_with_no_faces`: the fixture text holds an image with count
    0 followed by `0 0 0 0 0 0 0 0 0 0`, then an image with 2 faces, one of them invalid.
  - `test_match_faces_greedy_by_score_and_ignores_invalid`
  - `test_recall_by_width_bins`
  - `test_face_width_px_known_values`: 640 px at 70° and 1 m gives 68.6 ± 0.1; at 110° it gives
    33.6 ± 0.1; 320 px gives half.
  - `test_prepare_wider_refuses_members_outside_the_folder`: a zip holding `../evil.txt` raises
    `ValueError`.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_data.py tests/test_vision_metrics.py -q`
  - Expected: the new tests FAIL.
- [ ] **Step 3: Implement the WIDER parts.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_data.py tests/test_vision_metrics.py -q`
  - Expected: all pass.
- [ ] **Step 5: Download and check WIDER** (366 MB).
  - Run: `py -c "from pathlib import Path; from edgewatch.bench.vision_data import prepare_wider, read_wider_gt; p=prepare_wider(Path('data/vision_bench')); print(len(read_wider_gt(p/'wider_face_split'/'wider_face_val_bbx_gt.txt')))"`
  - Expected: 3226 images.
  - **Fallback:** only if the download is refused without a login, add
    `sweep_from_clip(detector, clip, reference)` to `vision_data.py`:
    - use the frames where YuNet at full size sees exactly one face;
    - downscale each so that face is 12–200 px wide, in 12 steps;
    - a hit is IoU ≥ 0.5 with the scaled reference box;
    - in the report, use it in place of WIDER and say so.
- [ ] **Step 6: Checkpoint.**
  - `git add` the four files.
  - Message: "vision bench: WIDER FACE recall by face width; face widths IRO sees".

### Task 12: YOLOv8n at 640 and 320, the person check and the Pi anchor

**Files:**
- Create: `scripts/export_yolov8n.py`, which runs in `.venv-torch` with ultralytics.
- Modify: `src/edgewatch/bench/vision_metrics.py`: `person_recall`; and the `PERSON` notes in
  `catalog.py`.
- Test: `tests/test_vision_metrics.py`

**Interfaces:**
- Produces:
  - `models/yolo/yolov8n_640.onnx` and `models/yolo/yolov8n_320.onnx`: Ultralytics'
    `YOLO("yolov8n.pt").export(format="onnx", imgsz=<size>, opset=17, simplify=True, dynamic=False)`,
    each renamed.
  - `person_recall(detect_fn, image_paths) -> dict`: `{n, found, recall}`, where `found` counts
    images with at least one person box.
  - In `catalog.py`:
    - `PUBLISHED = {"yolov8n_640": {"coco_map50_95": 37.3, "source": "Ultralytics README, COCO val2017, 640 px"}}`;
    - `PI5_YOLOV8N_ONNX_MS = 198.69`, with the source comment "Ultralytics Raspberry Pi guide, Pi 5,
      ONNX Runtime fp32, 640".

- [ ] **Step 1: Write the failing test.** `test_person_recall_counts_images_with_a_person`: a fake
  `detect_fn` returns a person for 3 of 4 paths, giving `{n: 4, found: 3, recall: 0.75}`.
- [ ] **Step 2: Run it and see it fail.**
  - Run: `py -m pytest tests/test_vision_metrics.py -q -k person`
  - Expected: FAIL.
- [ ] **Step 3: Implement it, and run the tests.**
  - Run: `py -m pytest tests/test_vision_metrics.py -q`
  - Expected: all pass.
- [ ] **Step 4: Write and run the export script.**
  - Run: `tpy scripts/export_yolov8n.py --out-dir models/yolo`
  - Expected: two files, with inputs `[1,3,640,640]` / `[1,3,320,320]` and outputs `[1,84,8400]` /
    `[1,84,2100]`.
  - Then run:
    `py -c "from edgewatch.perception.ort_detector import OrtDetector as D; print(D('models/yolo/yolov8n_320.onnx').input_shape)"`
  - Expected: `(320, 320, 3)`.
- [ ] **Step 5: Checkpoint.**
  - `git add` the script and the modified files.
  - Message: "vision bench: YOLOv8n exports at 640 and 320; person recall".

### Task 13: End-to-end pipelines with IRO's camera settings

**Files:**
- Create:
  - `src/edgewatch/bench/vision_e2e.py`;
  - `configs/vision/yunet_mobilefacenet.yaml`, `ultraface_mini_xception.yaml`,
    `yoloface_mobilenetv3_small.yaml`, `retinaface_efficientnet_lite0.yaml` and
    `retinaface_hsemotion.yaml`.
- Modify: `src/edgewatch/bench/vision_data.py`: `make_clip_640x480` and `speed_inputs`.
- Test: `tests/test_vision_e2e.py`

**Interfaces:**
- Consumes:
  - `EmotionPipeline` and `Settings.load(path, root=..., overrides=...)`;
  - `Sampler` from `bench/sysmon.py`;
  - `OrtDetector`;
  - the new detector kinds and classifiers.
- Produces:
  - `IRO_SETTINGS: list[str]`: the overrides from Global Constraints.
  - `make_clip_640x480(src: Path, dst: Path) -> Path`: centre-crops to 4:3, resizes to 640×480,
    keeps the fps, and writes `mp4v`.
  - `speed_inputs(clip: Path, out_dir: Path) -> tuple[Path, Path]` writes two `.npy` files:
    - frame 30 of the clip;
    - the largest YuNet face crop in it, resized to 96×96, or the frame's centre 160×160 if YuNet
      finds nothing.
  - `run_pipeline(config, clip, root, out_dir, max_side=320, person=None, person_every_s=0.5) -> dict`:
    - loads the settings with `IRO_SETTINGS + [f"emotion.detect_max_side={max_side}"]`, plus
      `camera.realtime_files=false` and `emotion.describe.vlm=none`;
    - builds `EmotionPipeline(run_dir=...)`;
    - for the person check, wraps `p.step` (as `emotion/bench.py:record_states` does) so that
      `OrtDetector(person, threads=2).detect(img)` runs every `person_every_s` of clip time;
    - samples with `Sampler` throughout;
    - returns
      `{config, clip, max_side, person, frames, wall_s, fps, ms_per_frame, detector_ms, emotion_ms, person_ms, cpu_pct_mean, rss_peak_mb}`.
  - **The config files** each start with `base: ../emotion.yaml` and set:
    - the `emotion.detector` named in the file name;
    - that detector's thresholds: UltraFace 0.7 / 0.3, RetinaFace 0.6 / 0.4, YOLO-face 0.5 / 0.45;
    - `emotion.backend: catalog` and `emotion.model: <key>`;
    - for UltraFace also `align: false`, since it has no eyes.
  - `yoloface_mobilenetv3_small.yaml` covers the pasted "balanced" pipeline (YOLOv8n-face +
    MobileNet). The design's list of pipelines missed it.

- [ ] **Step 1: Write the failing tests.**
  - `test_every_vision_config_loads_and_names_a_known_detector_and_model`:
    - for each `configs/vision/*.yaml`, `Settings.load` succeeds;
    - the detector is one of `yunet`, `mediapipe`, `ultraface`, `retinaface` or `yoloface`;
    - the model is in `CLASSIFIERS`.
  - `test_make_clip_640x480_crops_to_4_3`: a synthetic 1280×720, 5-frame clip with a red centre
    square and green side bars gives an output of 640×480 with 5 frames, a red centre and no green.
  - `test_run_pipeline_with_a_person_check_counts_calls`:
    - monkeypatch `EmotionPipeline` with the fakes from `tests/test_emotion.py`, and `OrtDetector`
      with a counter;
    - a 3 s fake clip gives 6 ± 1 person calls.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_e2e.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement the module, the functions and the configs.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_e2e.py -q`
  - Expected: all pass.
- [ ] **Step 5: Checkpoint.**
  - `git add` the files.
  - Message: "vision bench: end-to-end pipelines with IRO's camera settings".

### Task 14: `bench vision`: phases, conditions, Pi estimates and the report

**Files:**
- Create: `src/edgewatch/bench/vision.py`, `src/edgewatch/bench/vision_report.py`,
  `configs/bench_vision.yaml`
- Modify: `src/edgewatch/cli.py`: the `bench` `kind` choices gain `"vision"`; that path calls
  `bench.vision.run` and skips `report.build`.
- Test: `tests/test_vision_bench.py`

**Interfaces:**
- Consumes: everything above; `bench.new_run_dir` and `write_manifest`; `sysmon.cpu_temp_c` and
  `throttled`.
- Produces:
  - `conditions() -> dict` with these keys:
    - `time`, `host`, `platform`, `machine`, `cpu_model`, `cores_physical`, `cores_logical`, `ram_gb`;
    - `power`: `{on_ac, battery_pct}`, with `None` values when there's no sensor;
    - `cpu_load_pct`: a 1 s sample;
    - `versions`: `{python, numpy, onnxruntime, opencv, mediapipe | None}`;
    - `pi`: `{model, temp_c, throttled, governor, page_size}`, only the keys that can be read.
  - `pi_estimate(p50_ms, precision, runtime, factor, band=0.5) -> dict | None`:
    - returns `{"ms": p50*f, "low": p50*f*(1-band), "high": p50*f*(1+band)}` only when the model is
      `fp32` on `ort` and `factor` is set;
    - anything else returns `None`, which renders as "needs the Pi run".
  - `run(settings, bcfg, out: Path) -> dict`:
    - the phases come from `bcfg["vision"]["phases"]`: `prepare`, `accuracy`, `speed`, `detectors`,
      `person`, `e2e` and `report`;
    - after each phase, its results merge into `out/vision_results.json`, so phases can be rerun into
      the same `--out`;
    - each phase stores its own `conditions()`;
    - a model whose file is missing is recorded as `{"missing": how}`; it never crashes a phase.
  - The phases:
    - **prepare:** catalog fetch, `prepare_fer`, `prepare_wider`, both clips, `speed_inputs`.
    - **accuracy:** every classifier on the PrivateTest rows, given as grey-to-BGR crops in batches of
      `accuracy.batch`, then `score_fer2013` and `score_ferplus`.
    - **speed:**
      - classifiers × threads;
      - detectors × threads × `detector_sides` (fixed-input detectors at their native size only);
      - person models × threads;
      - the anchor, `yolov8n_640` at 4 threads;
      - for every model file, its size in MB and its `count_params`.
    - **detectors:** `evaluate_detector` for each detector and size, plus `face_width_table()`.
    - **person:** `person_recall` on `data/demo/samples.jsonl` images, plus `PUBLISHED`.
    - **e2e:** `run_pipeline` for configs × clips × `max_sides`, plus the `person_check` runs.
    - **report:**
      - factor = `PI5_YOLOV8N_ONNX_MS / anchor infer p50`, applied with `pi_estimate`, using the 4-thread
        factor for every thread count and labelled "anchored at 4 threads";
      - writes `out/report.md` from `render(results)`.
  - `render(results) -> str`. It has these sections, in this order:
    1. Conditions.
    2. Emotion classifiers: FER2013 and FER+ accuracy and macro-F1; score quality; p50/p95 at 1, 2
       and 4 threads; file MB, parameters, RSS after loading and peak; the Pi estimate; licence and
       training data.
       - Rows that are int8, OpenCV or MediaPipe say "needs the Pi run".
       - Each int8 row also shows its accuracy change and speed-up against its fp32 model.
       - C7 and C8 carry "not ruled out: colour models scored on a grey test set" instead of a rank.
    3. Per-class recall and confusion matrices.
    4. Face detectors: WIDER recall per bin at each size, FP per image, latency, memory, the Pi
       estimate and the licence.
    5. Face width IRO sees.
    6. Person detector: COCO mAP marked "published", demo recall as n/49, latency, the Pi estimate.
    7. End to end: ms per frame, fps, CPU %, 320 vs 640, with and without the person check.
    8. How the Pi estimates were made: the anchor ms, the factor and the band.
    9. What waits for the Pi run (YuNet, BlazeFace and the int8 speeds) and for a colour test set (C7
       and C8), and that IRO's real camera settings come later.

    It always prints the sentence "Mini-Xception's published 66% was chosen on PublicTest+PrivateTest,
    so its PrivateTest score here is slightly optimistic."
  - `configs/bench_vision.yaml`, under its `vision:` key:
    - `phases`, `data_dir: data/vision_bench`, `models_dir: models/emotion`, `yolo_dir: models/yolo`;
    - `classifiers` (all 13 keys), `detectors` (all 6), `person` (all 3);
    - `threads: [1, 2, 4]`, `detector_sides: [320, 640]`;
    - `timing: {warmup: 20, min_runs: 200, min_seconds: 5, max_seconds: 60}`, `accuracy: {batch: 64}`,
      `wider: {limit: null}`;
    - `e2e`:
      - `configs`: `configs/emotion.yaml`, `configs/emotion_fer.yaml` and the five vision configs;
      - `clips`: `data/vision_bench/clips/faces_640x480.mp4` and `eldercare_640x480.mp4`;
      - `max_sides: [320, 640]`;
      - `person_check: {configs: [configs/emotion.yaml, configs/emotion_fer.yaml], model: yolov8n_320, every_s: 0.5}`;
    - `pi: {anchor: yolov8n_640, anchor_threads: 4, band: 0.5}`.

    The clips come from `handoff/assets/faces_test.mp4` and from `VisionLearning_Project.mp4`, read
    from `~/Downloads` or else from `handoff/assets/`.

- [ ] **Step 1: Write the failing tests.**
  - `test_pi_estimate_only_for_fp32_onnx_runtime`: `pi_estimate(10, "fp32", "ort", 2.0)` gives
    `{"ms": 20, "low": 10, "high": 30}`. Each of `("int8","ort")`, `("fp32","opencv")`,
    `("fp16","mediapipe")` and a `None` factor gives `None`.
  - `test_conditions_survive_missing_sensors`:
    - monkeypatch `psutil.sensors_battery` to return `None`, `shutil.which` to return `None`, and
      `open` to raise `OSError` for paths under `/sys` and `/proc`;
    - `conditions()["power"] == {"on_ac": None, "battery_pct": None}`, and no exception is raised.
  - `test_render_labels_estimates_published_and_missing`: a synthetic results dict, with one fp32
    ORT row, one int8 row, a published COCO figure and one model marked `{"missing": "how"}`, renders
    "estimate", "needs the Pi run", "published", "missing: how", the Mini-Xception sentence and a
    conditions line.
  - `test_phases_merge_into_one_results_file`: with the phase functions monkeypatched to fakes,
    `run` once with `[speed]` and once with `[report]` into the same `out`; `vision_results.json` then
    holds both.
  - `test_cli_routes_bench_vision`: with `edgewatch.bench.vision.run` monkeypatched,
    `main(["bench", "vision", "--bench", "configs/bench_vision.yaml", "--out", str(tmp_path)])`
    returns 0 and `report.build` is not called.
- [ ] **Step 2: Run them and see them fail.**
  - Run: `py -m pytest tests/test_vision_bench.py -q`
  - Expected: FAIL.
- [ ] **Step 3: Implement `vision.py`, `vision_report.py`, the CLI branch and the config.**
- [ ] **Step 4: Run the tests and see them pass.**
  - Run: `py -m pytest tests/test_vision_bench.py -q`, then `py -m pytest -q`
  - Expected: all pass.
- [ ] **Step 5: Smoke-test the report on an empty run.**
  - Run: `py -m edgewatch bench vision --bench configs/bench_vision.yaml --bench-set "vision.phases=[report]" --out runs/vision-smoke`
  - Expected: `runs/vision-smoke/report.md` exists, and each section says "not run".
- [ ] **Step 6: Checkpoint.**
  - `git add` the files.
  - Message: "vision bench: bench vision command, Pi estimates and report".

### Task 15: Run the benchmark on this machine

- [ ] **Step 1: Check the conditions.** The machine is on AC power, heavy applications are closed,
  and `py -c "from edgewatch.bench.vision import conditions; print(conditions())"` prints the
  power state and CPU load.
- [ ] **Step 2: Ask the user for the go-ahead.** Give them the estimate:
  - prepare: about 10 min, including about 0.47 GB of downloads;
  - accuracy: about 15 min;
  - speed: about 15 min;
  - detectors: about 45 min;
  - person: about 2 min;
  - e2e: about 35 min.
- [ ] **Step 3: Run it.**
  - Run: `py -m edgewatch bench vision --bench configs/bench_vision.yaml`
  - Expected: `runs/<stamp>-vision/report.md` and `vision_results.json`, with no phase crashing.
    Missing models are listed with their `how`.
- [ ] **Step 4: Check the numbers are plausible before trusting them.** These are the ranges to
  expect:
  - deepface (C1): FER2013 PrivateTest accuracy around 0.50–0.65 (57.4% published, on PublicTest);
  - Mini-Xception: around 0.60–0.68;
  - FER+ VGG13 on FER+ labels: around 0.80–0.86 (84.7% published);
  - the anchor: YOLOv8n 640 at 4 threads in tens of ms on a laptop;
  - the Pi factor: between 1.5 and 4.

  If anything falls well outside, check that model's preprocessing and label order against the
  research note before reporting it.

### Task 16: The recommendation, `docs/VISION_BENCH.md` and the reviews

**Files:**
- Create:
  - `docs/VISION_BENCH.md`;
  - `handoff/bench/vision-bench-<date>/report.md` and `vision_results.json`, copied from the run.
    These are small text files with no model files.

- [ ] **Step 1: Write `docs/VISION_BENCH.md`.** Cover:
  - the conditions;
  - a summary table;
  - the recommendation:
    - which face detector and which emotion model;
    - the rates, for example a person check twice a second and the face pipeline at 10–15 Hz;
    - a Pi memory budget for a 4 GB and an 8 GB Pi. The vision rows are measured; Laya int8's
      about 0.8 GB and Ollama's about 2.5 GB are labelled as documented figures.
  - what waits for the Pi run, for a colour test set, and for IRO's real camera settings;
  - the Pi runbook:
    - **What to copy:** `models/emotion/`, `models/yolo/yolov8n_*.onnx`, `data/vision_bench/clips/`,
      `data/vision_bench/speed/`, `data/demo/`.
    - **A venv of its own:**
      `python3 -m venv ~/vision-bench/.venv && pip install -e ".[cv,local]" "opencv-python-headless==<laptop version>" && pip install --no-deps mediapipe==1.2.2 absl-py flatbuffers`.
    - **The one command:**
      `python -m edgewatch bench vision --bench configs/bench_vision.yaml --bench-set "vision.phases=[speed,person,e2e,report]"`.
    - **Over SSH:** the same steps with `rsync` / `scp` and `ssh`, then fetch `report.md` back.
    - **Leave IRO alone:** `~/pi`, `~/robot-venv`, the services and the secrets are never touched.
    - **If IRO's installer venv exists by then** (edgewatch's `.venv`, built on apt's `python3-opencv`):
      run the same command once there too, and note its `cv2.__version__`. That shows what IRO would
      really run.
  - In the recommendation, C7 and C8 are "not ruled out", never ranked out on FER2013 alone.
- [ ] **Step 2: Dispatch a fresh reviewer agent.**
  - Brief it to argue against the recommendation, with the report, `vision_results.json` and the code
    paths.
  - Fix each point it raises, or list it in the doc.
- [ ] **Step 3: Run the Codex review.**
  - Ask the user to run `/codex:adversarial-review`, or run it if they say so, before anything is
    committed, so the working tree holds the code and `docs/VISION_BENCH.md`.
  - Record its output in `handoff/codex-review.md`.
- [ ] **Step 4: Present the recommendation to the user,** to reach a consensus. Their next branch
  starts from it.
- [ ] **Step 5: Checkpoint.**
  - `git add docs/VISION_BENCH.md handoff/bench/vision-bench-*`
  - Commit only when asked.

### Task 17: The handoff

- [ ] **Step 1: Update the handoff files.**
  - `handoff/README.md` gets the state, the results, the recommendation and the next steps.
  - `prompt.txt` gets the next session's steps.
  - `CLAUDE.md` and `HANDOFF.md` get the branch line.
  - The design's status line.
  - The memory notes, plus their copies in `handoff/memory/`.
- [ ] **Step 2: Commit and push** when the user asks. Confirm the repo is still private first: an
  anonymous `https://api.github.com/repos/PrithiveenKumaarRamkumar/edgewatch` request must return
  404.
