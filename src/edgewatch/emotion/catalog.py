"""The vision benchmark's model catalog: every candidate face detector and emotion classifier, described
once (file, sources, input spec, labels, licence), with downloads verified by size and sha256.

A file with no URLs is built or copied locally; `how` says how. Files that exist already in faces.MODEL_FILES
take their names and URLs from there."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from .classifier import EMOTIONS, FERPLUS_LABELS
from .faces import MODEL_FILES

PROFILE_WORDS = frozenset(EMOTIONS) | {"contempt"}


@dataclass(frozen=True)
class ModelFile:
    name: str
    urls: tuple[str, ...]
    size: int | None
    sha256: str | None
    how: str = ""


@dataclass(frozen=True)
class ClassifierSpec:
    key: str
    title: str
    file: ModelFile
    labels: tuple[str, ...]          # output order, in the profile's words
    size_px: int
    colour: str                      # "grey", "grey3" or "rgb"
    layout: str                      # "nchw" or "nhwc"
    scale: float
    mean: tuple[float, ...]
    std: tuple[float, ...]
    interpolation: str               # "area", "linear" or "cubic"
    outputs: str                     # "probs" or "logits"
    batch1: bool                     # the graph takes exactly one face per run
    align: str                       # "crop" or "five_point"
    precision: str                   # "fp32" or "int8"
    runtime: str                     # "ort" or "opencv"
    trained_on: str
    licence: str
    builtin: str | None = None       # "deepface" or "ferplus": the existing classes


@dataclass(frozen=True)
class DetectorSpec:
    key: str
    title: str
    file: ModelFile
    kind: str                        # yunet, mediapipe, ultraface, retinaface or yoloface
    landmarks: bool
    precision: str
    runtime: str
    licence: str


_HF = "https://huggingface.co"
_MFN = f"{_HF}/opencv/facial_expression_recognition/resolve/main/"
_MFN_FP32 = "facial_expression_recognition_mobilefacenet_2022july.onnx"
_MFN_INT8 = "facial_expression_recognition_mobilefacenet_2022july_int8.onnx"
_MEAN3, _STD3 = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
_HALF3 = (0.5, 0.5, 0.5)
_QUANTIZE = "python -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz"


def _int8(spec: ClassifierSpec, file: ModelFile) -> ClassifierSpec:
    return replace(spec, key=spec.key + "_int8", title=spec.title + " int8", file=file, precision="int8")


def _built_int8(name: str) -> ModelFile:
    return ModelFile(name, (), None, None, how=_QUANTIZE)


def _classifiers() -> dict[str, ClassifierSpec]:
    em_name, em_urls = MODEL_FILES["emotion"]
    deepface = ClassifierSpec(
        "deepface", "deepface emotion CNN",
        ModelFile(em_name, tuple(em_urls), 5_947_004, "2131942f16003c515f6b1fb09827f9eef111048f033bcc477fbb71f0d446f2a9"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.onnx
        EMOTIONS, 48, "grey", "nhwc", 1 / 255, (0.0,), (1.0,), "area", "probs", False, "crop", "fp32", "ort",
        "FER2013 7", "MIT", builtin="deepface")
    ferplus = ClassifierSpec(
        "ferplus", "FER-Plus (vicksam/fer-model)",
        ModelFile("ferplus_pd.onnx", (), 697_379, "638d92b76fd5f7a3eff7f3f8f4d69a408068cbdffb915c99f37fe270077dafda", how="copy handoff/assets/ferplus_pd.onnx"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from handoff/assets/ferplus_pd.onnx (the local FER+ conversion)
        FERPLUS_LABELS, 48, "grey", "nhwc", 1 / 255, (0.0,), (1.0,), "area", "logits", False, "crop", "fp32", "ort",
        "FER+ 8", "no licence (own robot only)", builtin="ferplus")
    mini = ClassifierSpec(
        "mini_xception", "Mini-Xception",
        ModelFile("mini_xception.onnx", (), None, None, how=".venv-torch's python scripts/port_mini_xception.py"),
        EMOTIONS, 64, "grey", "nchw", 1 / 255, (0.5,), (0.5,), "linear", "probs", False, "crop", "fp32", "ort",
        "FER2013 7", "MIT")
    vgg = ClassifierSpec(  # raw 0-255 in: the graph normalises; outputs=logits: row sums 0.46..0.54, minimum -2.97 (2026-11-11)
        "ferplus_vgg13", "FER+ VGG13 (ONNX model zoo)",
        ModelFile("emotion-ferplus-8.onnx",
                  (f"{_HF}/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",),
                  35_040_571, "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx
        FERPLUS_LABELS, 64, "grey", "nchw", 1.0, (0.0,), (1.0,), "linear", "logits", True, "crop", "fp32", "ort",
        "FER+ 8", "MIT")
    mnv3 = ClassifierSpec(
        "mobilenetv3_small", "MobileNetV3-Small",
        ModelFile("mobilenetv3_small_fer2013.onnx", (), None, None,
                  how=".venv-torch's python scripts/train_fer_cnn.py --arch mobilenetv3_small"),
        EMOTIONS, 112, "grey3", "nchw", 1 / 255, _MEAN3, _STD3, "linear", "logits", False, "crop", "fp32", "ort",
        "FER2013 7, fine-tuned here from torchvision ImageNet weights", "BSD-3 code, ImageNet terms")
    eff = ClassifierSpec(
        "efficientnet_lite0", "EfficientNet-Lite0",
        ModelFile("efficientnet_lite0_fer2013.onnx", (), None, None,
                  how=".venv-torch's python scripts/train_fer_cnn.py --arch efficientnet_lite0"),
        EMOTIONS, 112, "grey3", "nchw", 1 / 255, _HALF3, _HALF3, "linear", "logits", False, "crop", "fp32", "ort",
        "FER2013 7, fine-tuned here from timm/tf_efficientnet_lite0.in1k", "Apache-2.0")
    mfn = ClassifierSpec(  # outputs=logits: 5 random inputs gave rows summing to -0.18..0.06, minimum -3.97 (2026-11-11)
        "mobilefacenet", "MobileFaceNet (OpenCV zoo)",
        ModelFile(_MFN_FP32, (_MFN + _MFN_FP32,), 4_791_892, "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://huggingface.co/opencv/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx
        ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"), 112, "rgb", "nchw", 1 / 255,
        _HALF3, _HALF3, "linear", "logits", True, "five_point", "fp32", "ort",
        "RAF-DB 7", "Apache-2.0 (RAF-DB is research-only)")
    hse = ClassifierSpec(  # outputs=logits: 5 random inputs gave rows summing to 14.2..14.9, all > 0.96 (2026-11-11)
        "hsemotion_b0", "HSEmotion EfficientNet-B0",
        ModelFile("enet_b0_8_best_vgaf.onnx",
                  ("https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/"
                   "enet_b0_8_best_vgaf.onnx",), 16_039_595, "fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/sb-ai-lab/EmotiEffLib/raw/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx
        ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"), 224, "rgb", "nchw",
        1 / 255, _MEAN3, _STD3, "linear", "logits", False, "crop", "fp32", "ort",
        "AffectNet 8", "Apache-2.0 (AffectNet is research-only)")
    out = [
        deepface, ferplus,
        mini, _int8(mini, _built_int8("mini_xception_int8.onnx")),
        vgg, _int8(vgg, ModelFile(
            "emotion-ferplus-12-int8.onnx",
            (f"{_HF}/onnxmodelzoo/emotion-ferplus-12-int8/resolve/main/emotion-ferplus-12-int8.onnx",),
            19_300_656, "3e47195d79e9593294df9e81a6d296a1e10969b68a717284081c29493a0ff5f1")),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://huggingface.co/onnxmodelzoo/emotion-ferplus-12-int8/resolve/main/emotion-ferplus-12-int8.onnx
        mnv3, _int8(mnv3, _built_int8("mobilenetv3_small_fer2013_int8.onnx")),
        eff, _int8(eff, _built_int8("efficientnet_lite0_fer2013_int8.onnx")),
        # the int8 file loads and runs on ORT (runtime stays "ort"): row sums -0.23..0, minimum -3.79, so logits (2026-11-11)
        mfn, _int8(mfn, ModelFile(_MFN_INT8, (_MFN + _MFN_INT8,), 1_364_007, "f0d7093aff10e2638c734c5f18a6a7eabd2b9239b20bdb9b8090865a6f69a1ed")),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://huggingface.co/opencv/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july_int8.onnx
        hse,
    ]
    return {s.key: s for s in out}


def _detectors() -> dict[str, DetectorSpec]:
    y_name, y_urls = MODEL_FILES["yunet"]
    b_name, b_urls = MODEL_FILES["blazeface"]
    zoo = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    out = [
        DetectorSpec("yunet", "YuNet", ModelFile(y_name, tuple(y_urls), 232_589, "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
                     "yunet", True, "fp32", "opencv", "MIT"),
        DetectorSpec("yunet_int8", "YuNet int8",
                     ModelFile("face_detection_yunet_2023mar_int8.onnx", (zoo + "face_detection_yunet_2023mar_int8.onnx",),
                               100_416, "321aa5a6afabf7ecc46a3d06bfab2b579dc96eb5c3be7edd365fa04502ad9294"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar_int8.onnx
                     "yunet", True, "int8", "opencv", "MIT"),
        DetectorSpec("mediapipe", "MediaPipe BlazeFace",
                     ModelFile(b_name, tuple(b_urls), 229_746, "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
                     "mediapipe", False, "fp16", "mediapipe", "Apache-2.0"),
        DetectorSpec("ultraface", "UltraFace RFB-320",
                     ModelFile("version-RFB-320.onnx",
                               ("https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/"
                                "master/models/onnx/version-RFB-320.onnx",), 1_270_727, "34cd7e60aeff28744c657de7a3dc64e872d506741de66987f3426f2b79f88017"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://raw.githubusercontent.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/master/models/onnx/version-RFB-320.onnx
                     "ultraface", False, "fp32", "ort", "MIT"),
        DetectorSpec("retinaface", "RetinaFace MobileNet0.25",
                     ModelFile("retinaface_mv1_0.25.onnx",
                               ("https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/"
                                "retinaface_mv1_0.25.onnx",), 1_736_694, "b7a7acab55e104dce6f32cdfff929bd83946da5cd869b9e2e9bdffafd1b7e4a5"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_mv1_0.25.onnx
                     "retinaface", True, "fp32", "ort", "MIT"),
        DetectorSpec("yoloface", "YOLOv8n-face",
                     ModelFile("yolov8n-face-lindevs.onnx",
                               ("https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx",),
                               12_250_955, "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx
                     "yoloface", False,  # the lindevs ONNX outputs (1,5,8400): box + score only
                     "fp32", "ort", "MIT file; Ultralytics' AGPL-3.0 claim"),
    ]
    return {d.key: d for d in out}


CLASSIFIERS: dict[str, ClassifierSpec] = _classifiers()
DETECTORS: dict[str, DetectorSpec] = _detectors()
PERSON: dict[str, ModelFile] = {
    "yolov8n_hailo_640": ModelFile("yolov8n.onnx", (), None, None, how="python -m edgewatch models download-onnx"),
    "yolov8n_640": ModelFile("yolov8n_640.onnx", (), None, None, how=".venv-torch's python scripts/export_yolov8n.py"),
    "yolov8n_320": ModelFile("yolov8n_320.onnx", (), None, None, how=".venv-torch's python scripts/export_yolov8n.py"),
}
PUBLISHED = {"yolov8n_640": {"coco_map50_95": 37.3, "source": "Ultralytics README, COCO val2017, 640 px"}}
# Ultralytics Raspberry Pi guide, Pi 5, ONNX Runtime fp32, 640: the anchor for the Pi estimates
PI5_YOLOV8N_ONNX_MS = 198.69
SOURCES: dict[str, ModelFile] = {  # porting inputs
    "mini_xception_hdf5": ModelFile(
        "fer2013_mini_XCEPTION.102-0.66.hdf5",
        ("https://raw.githubusercontent.com/oarriaga/face_classification/master/trained_models/emotion_models/"
         "fer2013_mini_XCEPTION.102-0.66.hdf5",), 872_856, "59534287fdfb125e30a94400296c25ea9f5d706fca93dd8adbbbed916799ea0e"),
        # recorded 2026-11-11 on the second laptop (Surface Laptop 3) from https://raw.githubusercontent.com/oarriaga/face_classification/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, f: ModelFile) -> str:
    """The file's sha256. A size or digest mismatch (truncated download, changed upstream) deletes it."""
    path = Path(path)
    size = path.stat().st_size
    if f.size is not None and size != f.size:
        path.unlink()
        raise ValueError(f"{f.name}: {size} bytes, expected {f.size}; deleted")
    digest = sha256_file(path)
    if f.sha256 is not None and digest != f.sha256:
        path.unlink()
        raise ValueError(f"{f.name}: sha256 {digest} does not match the pinned {f.sha256}; deleted")
    return digest


def fetch(f: ModelFile, directory: Path) -> Path:
    """The verified file in `directory`: present already, else downloaded from the first URL that works. A present
    file that fails verification is deleted and, when it has URLs, downloaded again; a built or copied one is
    refused (ValueError). A built or copied file that is missing raises FileNotFoundError saying how to make it."""
    from .. import models

    dest = Path(directory) / f.name
    if dest.exists():
        try:
            verify(dest, f)
            return dest
        except ValueError:
            if not f.urls:      # nothing to download it from: refused (verify deleted it)
                raise
    if not f.urls:
        raise FileNotFoundError(f"{f.name} missing: {f.how}")
    error = None
    for url in f.urls:
        try:
            models.download(url, dest, expected_size=f.size, quiet=True)
            error = None
            break
        except Exception as e:  # try the next mirror
            error = e
    if error is not None:
        raise RuntimeError(f"{f.name}: download failed ({error})")
    verify(dest, f)
    return dest


def needed(ecfg: dict) -> list[ModelFile]:
    """The catalog files a config's detector and model need (a haar or unknown detector needs none)."""
    out: list[ModelFile] = []
    kind = ecfg.get("detector", "yunet")
    if kind == "yunet":
        name = ecfg.get("yunet_model", "face_detection_yunet_2023mar.onnx")
        out += [d.file for d in DETECTORS.values() if d.kind == "yunet" and d.file.name == name]
    elif kind in DETECTORS:
        out.append(DETECTORS[kind].file)
    backend = ecfg.get("backend", "onnx")
    if backend == "catalog":
        out.append(CLASSIFIERS[ecfg["model"]].file)
    elif backend == "onnx":
        out.append(CLASSIFIERS["deepface"].file)
    elif backend == "ferplus":
        out.append(CLASSIFIERS["ferplus"].file)
    return out
