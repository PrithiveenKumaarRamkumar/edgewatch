"""Facial emotion classification with deepface's emotion model.

deepface (serengil/deepface, MIT) classifies seven emotions with a small CNN trained on FER-2013,
from a 48x48 grayscale face. deepface publishes that model as an ONNX graph and, since 0.0.104,
runs it on onnxruntime when neither TensorFlow nor PyTorch is installed. `EmotionModel` runs the
same graph in-process and feeds it exactly as DeepFace.analyze does (`preprocess`), so it needs
neither the deepface package nor TensorFlow. `python -m edgewatch emotion check`, run where deepface
is installed, compares the two face by face.

`DeepFaceBackend` calls the deepface package itself on each face crop, as the facial_reaction script
does (DeepFace.analyze(face, actions=["emotion"])); it needs `pip install deepface`.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")  # deepface's EMOTION_LABELS order
NEGATIVE = ("angry", "disgust", "fear", "sad")
# vicksam/fer-model's FER-Plus order (data.py FER_PLUS_CLASS_MAPPING: neutral, happiness, surprise, sadness,
# anger, disgust, fear, contempt), in the words the rest of the profile and the dashboard use
FERPLUS_LABELS = ("neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt")


def preprocess(face_bgr: np.ndarray) -> np.ndarray:
    """A face crop (BGR, uint8) -> the 48x48 float32 grayscale image the emotion model reads, by
    DeepFace.analyze's steps: scale to [0, 1] (detection.extract_faces), fit into 224x224 with black
    padding (preprocessing.resize_image), then grayscale and resize to 48x48
    (EmotionClient._preprocess_image)."""
    import cv2

    img = face_bgr / 255  # float64, as extract_faces divides the uint8 crop
    f = min(224 / img.shape[0], 224 / img.shape[1])
    img = cv2.resize(img, (max(1, int(img.shape[1] * f)), max(1, int(img.shape[0] * f))))
    d0, d1 = 224 - img.shape[0], 224 - img.shape[1]
    img = np.pad(img, ((d0 // 2, d0 - d0 // 2), (d1 // 2, d1 - d1 // 2), (0, 0)), "constant")
    if img.shape[:2] != (224, 224):
        img = cv2.resize(img, (224, 224))
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1:  # never for crops scaled above; kept so the steps match deepface's
        img = img / 255.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 48))


def ort_session(path: str | Path, threads: int = 1):
    """A CPU session for a small model: few threads, no spinning, so it leaves the cores to the face
    detector and the VLM (opencv_threads: auto)."""
    from .. import winrt

    ort = winrt.import_onnxruntime()
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads or 1)
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class EmotionModel:
    """deepface's emotion graph on ONNX Runtime. predict(crops) -> (n, 7) probabilities (rows sum to 1)."""

    name = "deepface-emotion (onnx)"
    labels = EMOTIONS

    def __init__(self, path: str | Path, threads: int = 1):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install")
        t0 = time.perf_counter()
        self.session = ort_session(path, threads)
        self.load_s = time.perf_counter() - t0
        self.input = self.session.get_inputs()[0].name

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(EMOTIONS)), np.float32)
        x = np.stack([preprocess(c) for c in crops])[..., None].astype(np.float32)  # (n, 48, 48, 1)
        p = np.asarray(self.session.run(None, {self.input: x})[0], dtype=np.float64)
        return p / p.sum(axis=1, keepdims=True)  # DeepFace.analyze normalizes by the sum too


def preprocess_ferplus(face_bgr: np.ndarray) -> np.ndarray:
    """A face crop (BGR, uint8) -> 48x48 grayscale in [0, 1], as fer-model trains (FER's 48x48 grayscale
    images, ImageDataGenerator(rescale=1/255)) and as its tflite_utils feeds the model. INTER_AREA,
    because webcam faces are shrunk ~5-10x to reach 48 px."""
    import cv2

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    return (cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA) / 255.0).astype(np.float32)


class FerPlusModel:
    """vicksam/fer-model (FER-Plus, 8 classes, 0.17M parameters). Its graph ends in logits, so the
    probabilities are a softmax here. Runs a .onnx (converted from the author's .tflite by
    scripts/convert_fer_model.py; identical to 5e-6) on ONNX Runtime, or the .tflite itself on LiteRT
    (ai-edge-litert) where that runtime loads."""

    labels = FERPLUS_LABELS

    def __init__(self, path: str | Path, threads: int = 1):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: convert it with scripts/convert_fer_model.py (docs/EMOTION_FER.md)")
        t0 = time.perf_counter()
        if path.suffix == ".tflite":
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError as e:
                raise RuntimeError("a .tflite ferplus_model needs LiteRT: pip install ai-edge-litert (it does not load on "
                                   "every Windows machine; the converted .onnx always works)") from e

            self._it = Interpreter(model_path=str(path), num_threads=int(threads or 1))
            self._it.allocate_tensors()
            self._in, self._out = self._it.get_input_details()[0]["index"], self._it.get_output_details()[0]["index"]
            self.session, self.name = None, "fer-plus (tflite)"
        else:
            self.session = ort_session(path, threads)
            self.input, self.name = self.session.get_inputs()[0].name, "fer-plus (onnx)"
        self.load_s = time.perf_counter() - t0

    def logits(self, x: np.ndarray) -> np.ndarray:
        if self.session is not None:
            return np.asarray(self.session.run(None, {self.input: x})[0], dtype=np.float64)
        rows = []
        for xi in x:  # the exported graph has a fixed batch of 1
            self._it.set_tensor(self._in, xi[None])
            self._it.invoke()
            rows.append(self._it.get_tensor(self._out)[0])
        return np.asarray(rows, dtype=np.float64)

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.labels)), np.float32)
        z = self.logits(np.stack([preprocess_ferplus(c) for c in crops])[..., None])
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


class DeepFaceBackend:
    """The deepface package itself, per crop: DeepFace.analyze(crop, actions=["emotion"]). detector
    "skip" scores the crop as it is; "opencv" re-detects and aligns inside it, as facial_reaction's
    script does (DeepFace's default detector with enforce_detection=False)."""

    labels = EMOTIONS

    def __init__(self, detector: str = "skip", align: bool = True):
        from .. import winrt

        winrt.ensure_msvc_runtime()  # deepface imports onnxruntime itself
        from deepface import DeepFace

        self._df = DeepFace
        self.detector, self.align = detector, bool(align)
        self.name = f"deepface {getattr(__import__('deepface'), '__version__', '?')} (analyze, {detector})"

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        rows = []
        for c in crops:
            r = self._df.analyze(c, actions=["emotion"], detector_backend=self.detector, enforce_detection=False,
                                 align=self.align, silent=True)
            e = r[0]["emotion"]
            rows.append([float(e[k]) / 100.0 for k in EMOTIONS])
        p = np.asarray(rows, dtype=np.float64).reshape(-1, len(EMOTIONS))
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


def make_classifier(ecfg: dict, models_dir: str | Path, root: str | Path | None = None):
    """root: the Settings root that a relative emotion.ferplus_model is resolved against (default: the
    current directory)."""
    from .faces import model_path

    backend = ecfg.get("backend", "onnx")
    if backend == "onnx":
        return EmotionModel(model_path(models_dir, "emotion"), ecfg.get("threads", 1))
    if backend == "deepface":
        return DeepFaceBackend(ecfg.get("deepface_detector", "skip"), ecfg.get("align", True))
    if backend == "ferplus":
        p = Path(ecfg.get("ferplus_model") or Path(models_dir) / "ferplus_pd.onnx").expanduser()
        return FerPlusModel(p if p.is_absolute() or root is None else Path(root) / p, ecfg.get("threads", 1))
    if backend == "catalog":
        from .onnx_classifier import classifier_for  # imports the catalog, which imports this module

        return classifier_for(ecfg["model"], Path(models_dir), ecfg.get("threads", 1))
    raise ValueError(f"emotion.backend must be onnx, ferplus, deepface or catalog, not {backend!r}")
