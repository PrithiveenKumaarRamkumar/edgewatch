"""Faces for the emotion profile: detectors, the crop the emotion model reads, and the model files.

Two detectors, both OpenCV, no deep-learning framework:
  yunet  OpenCV's CNN face detector (opencv_zoo, MIT), the default. It also returns the eyes, which
         level the face before the emotion model, as DeepFace.analyze(align=True) does.
  haar   OpenCV's frontal-face cascade, what the facial_reaction project uses
         (detectMultiScale(gray, 1.1, 5, minSize=30)), with OpenCV's eye cascade for the eyes, as
         deepface's "opencv" detector does. OpenCV 5 keeps CascadeClassifier only in the contrib
         build (opencv-contrib-python-headless, which deepface itself requires) and no longer ships
         the cascade files, so they are downloaded from OpenCV 4.9.0's data, as deepface does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_FILES = {
    # deepface's emotion CNN (FER-2013, 7 classes) as the ONNX graph deepface itself publishes
    "emotion": ("facial_expression_model_weights.onnx", [
        "https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.onnx",
        "https://huggingface.co/serengil/deepface/resolve/main/facial_expression_model_weights.onnx"]),
    "yunet": ("face_detection_yunet_2023mar.onnx", [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"]),
    "haar_face": ("haarcascade_frontalface_default.xml", [
        "https://github.com/opencv/opencv/raw/4.9.0/data/haarcascades/haarcascade_frontalface_default.xml"]),
    "haar_eye": ("haarcascade_eye.xml", [
        "https://github.com/opencv/opencv/raw/4.9.0/data/haarcascades/haarcascade_eye.xml"]),
    # MediaPipe's BlazeFace short-range face detector (faces within ~2 m: webcam distance), Apache-2.0
    "blazeface": ("blaze_face_short_range.tflite", [
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/"
        "blaze_face_short_range.tflite"]),
}


def model_path(models_dir: str | Path, key: str) -> Path:
    return Path(models_dir) / MODEL_FILES[key][0]


def needed_files(ecfg: dict) -> list[str]:
    """The MODEL_FILES a profile uses: its face detector, and deepface's emotion graph for backend onnx
    (the ferplus model is converted locally, the deepface backend downloads its own)."""
    keys = {"yunet": ["yunet"], "mediapipe": ["blazeface"], "haar": ["haar_face", "haar_eye"]}.get(
        ecfg.get("detector", "yunet"), [])
    return (["emotion"] if ecfg.get("backend", "onnx") == "onnx" else []) + keys


def install(models_dir: str | Path, keys=None) -> list[Path]:
    """Download the model files that are missing (each from its first URL that works)."""
    from ..models import download

    out = []
    for key in keys or MODEL_FILES:
        name, urls = MODEL_FILES[key]
        error = None
        for url in urls:
            try:
                out.append(download(url, Path(models_dir) / name))
                error = None
                break
            except Exception as e:  # try the next mirror
                error = e
        if error is not None:
            raise RuntimeError(f"{name}: download failed ({error})")
    return out


@dataclass
class Face:
    box: tuple[int, int, int, int]                                  # x, y, w, h in frame pixels
    score: float
    eyes: tuple[tuple[float, float], tuple[float, float]] | None = None  # image-left eye, image-right eye
    # five points: image-left eye, image-right eye, nose tip, image-left mouth corner, image-right mouth corner
    landmarks: tuple[tuple[float, float], ...] | None = None


# the five-point template of opencv_zoo's facial_fer_model.py, for a 112x112 aligned face
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def order_landmarks(points) -> tuple[tuple[float, float], ...]:
    """Eyes sorted by x, the nose third, the mouth corners sorted by x (detectors differ in their order)."""
    p = [(float(x), float(y)) for x, y in points]
    return (*sorted(p[0:2]), p[2], *sorted(p[3:5]))


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 2x3 least-squares scale + rotation + translation (no reflection) taking src onto dst
    (Umeyama 1991): dst ~ M @ [src; 1]. Source points that all coincide define no scale or rotation: ValueError."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    if not s0.var(0).sum() > 1e-12:
        raise ValueError("similarity_transform: the source points coincide")
    u, s, vt = np.linalg.svd(d0.T @ s0 / len(src))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        s[-1] *= -1
        r = u @ vt
    scale = s.sum() / s0.var(0).sum()
    t = mu_d - scale * r @ mu_s
    return np.hstack([scale * r, t[:, None]])


def align_five_point(img: np.ndarray, landmarks, size: int = 112) -> np.ndarray:
    """The face warped so its five landmarks sit on the ArcFace template, as a size x size image."""
    import cv2

    m = similarity_transform(np.asarray(landmarks, np.float64), ARCFACE_112.astype(np.float64) * size / 112)
    return cv2.warpAffine(img, m, (size, size))


def _clip(x: float, y: float, w: float, h: float, width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(width, int(x + w)), min(height, int(y + h))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


class YuNetDetector:
    name = "yunet"

    def __init__(self, path: str | Path, score_threshold: float = 0.9, nms_threshold: float = 0.3,
                 max_side: int = 640):
        import cv2

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install")
        try:  # OpenCV 5 warns that its new dnn engine ignores target hints; harmless here
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except AttributeError:
            pass
        self._cv2 = cv2
        self.max_side = int(max_side)
        self.score_threshold = float(score_threshold)
        self.det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), self.score_threshold, float(nms_threshold), 5000)
        self._size = None

    def input_scale(self, h: int, w: int) -> float:
        """The x-scale of the image the model reads."""
        return min(1.0, self.max_side / max(h, w))

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        r = min(1.0, self.max_side / max(h, w))  # the graph was exported for at most 640 px, as deepface feeds it
        small = self._cv2.resize(img, (max(1, int(w * r)), max(1, int(h * r)))) if r < 1 else img
        size = (small.shape[1], small.shape[0])
        if size != self._size:
            self.det.setInputSize(size)
            self._size = size
        _, rows = self.det.detect(small)
        faces = []
        for f in rows if rows is not None else []:
            eyes = sorted(((float(f[4]) / r, float(f[5]) / r), (float(f[6]) / r, float(f[7]) / r)))
            landmarks = order_landmarks(np.asarray(f[4:14], np.float64).reshape(5, 2) / r)
            faces.append(Face(_clip(f[0] / r, f[1] / r, f[2] / r, f[3] / r, w, h), float(f[-1]), (eyes[0], eyes[1]),
                              landmarks))
        return [f for f in faces if f.box[2] > 0 and f.box[3] > 0]


class HaarDetector:
    name = "haar"

    def __init__(self, face_xml: str | Path, eye_xml: str | Path | None = None, scale_factor: float = 1.1,
                 min_neighbors: int = 5, min_size: int = 30):
        import cv2

        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("OpenCV 5 moved the Haar cascades to the contrib build: replace opencv-python-headless "
                               "with opencv-contrib-python-headless, or use emotion.detector: yunet")
        self._cv2 = cv2
        self.face = cv2.CascadeClassifier(str(face_xml))
        if self.face.empty():
            raise FileNotFoundError(f"{face_xml} missing or unreadable: python -m edgewatch emotion install")
        self.eye = cv2.CascadeClassifier(str(eye_xml)) if eye_xml and Path(eye_xml).exists() else None
        self.scale_factor, self.min_neighbors, self.min_size = float(scale_factor), int(min_neighbors), int(min_size)

    def input_scale(self, h: int, w: int) -> float:
        return 1.0

    def detect(self, img: np.ndarray) -> list[Face]:
        gray = self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY)
        rects = self.face.detectMultiScale(gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
                                           minSize=(self.min_size, self.min_size))
        return [Face((int(x), int(y), int(w), int(h)), 1.0, self._eyes(gray[y:y + h, x:x + w], x, y))
                for x, y, w, h in (rects if len(rects) else [])]

    def _eyes(self, roi: np.ndarray, x0: int, y0: int):
        """The two largest eye detections, as deepface's OpenCv.find_eyes picks them."""
        if self.eye is None:
            return None
        found = self.eye.detectMultiScale(roi, 1.1, 10)
        if len(found) < 2:
            return None
        two = sorted(found, key=lambda e: e[2] * e[3], reverse=True)[:2]
        centers = sorted((x0 + ex + ew / 2, y0 + ey + eh / 2) for ex, ey, ew, eh in two)
        return (centers[0], centers[1])


class MediaPipeDetector:
    """MediaPipe Tasks FaceDetector (BlazeFace short range): a box, a score and 6 keypoints per face
    (both eyes, nose tip, mouth, both ears); the eyes level the crop as with YuNet. Needs the
    `mediapipe` package; on a machine with only opencv-python-headless install it with --no-deps
    (docs/EMOTION_FER.md), since its declared opencv-contrib-python would clash with it."""

    name = "mediapipe"

    def __init__(self, path: str | Path, min_confidence: float = 0.5, max_side: int = 640):
        import os

        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install")
        os.environ.setdefault("GLOG_minloglevel", "2")  # MediaPipe's native INFO lines
        from .. import winrt

        winrt.ensure_msvc_runtime()
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:
            raise RuntimeError("emotion.detector: mediapipe needs the mediapipe package "
                               "(pip install --no-deps mediapipe absl-py flatbuffers matplotlib sounddevice)") from e
        import cv2

        self._cv2, self._mp = cv2, mp
        self.max_side = int(max_side)
        self.score_threshold = float(min_confidence)
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(path)), min_detection_confidence=self.score_threshold))

    def input_scale(self, h: int, w: int) -> float:
        """The x-scale of the image the model reads."""
        return min(1.0, self.max_side / max(h, w))

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        r = min(1.0, self.max_side / max(h, w))
        small = self._cv2.resize(img, (max(1, int(w * r)), max(1, int(h * r)))) if r < 1 else img
        sh, sw = small.shape[:2]
        rgb = np.ascontiguousarray(self._cv2.cvtColor(small, self._cv2.COLOR_BGR2RGB))
        res = self.det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        faces = []
        for d in res.detections:
            b = d.bounding_box
            kp = d.keypoints or []
            eyes = sorted(((k.x * sw / r, k.y * sh / r) for k in kp[:2])) if len(kp) >= 2 else None
            faces.append(Face(_clip(b.origin_x / r, b.origin_y / r, b.width / r, b.height / r, w, h),
                              float(d.categories[0].score) if d.categories else 0.0,
                              (eyes[0], eyes[1]) if eyes else None))
        return [f for f in faces if f.box[2] > 0 and f.box[3] > 0]

    def close(self) -> None:
        self.det.close()


def make_detector(ecfg: dict, models_dir: str | Path):
    kind = ecfg.get("detector", "yunet")
    if kind == "mediapipe":
        return MediaPipeDetector(model_path(models_dir, "blazeface"), ecfg.get("score_threshold", 0.5),
                                 ecfg.get("detect_max_side", 640))
    if kind in ("ultraface", "retinaface", "yoloface"):
        from . import catalog, onnx_faces

        path = Path(models_dir) / catalog.DETECTORS[kind].file.name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install --catalog")
        cls = {"ultraface": onnx_faces.UltraFaceDetector, "retinaface": onnx_faces.RetinaFaceDetector,
               "yoloface": onnx_faces.YoloFaceDetector}[kind]
        threads = int(ecfg.get("detector_threads", 2))
        if kind == "ultraface":  # a fixed 320x240 input: detect_max_side does not apply
            return cls(path, ecfg.get("score_threshold", 0.7), ecfg.get("nms_threshold", 0.3), threads)
        defaults = {"retinaface": (0.6, 0.4), "yoloface": (0.5, 0.45)}[kind]
        return cls(path, ecfg.get("score_threshold", defaults[0]), ecfg.get("nms_threshold", defaults[1]),
                   ecfg.get("detect_max_side", 640), threads)
    if kind == "yunet":
        name = ecfg.get("yunet_model", MODEL_FILES["yunet"][0])
        path = Path(models_dir) / name
        if name != MODEL_FILES["yunet"][0] and not path.exists():
            raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install --catalog")
        return YuNetDetector(path, ecfg.get("score_threshold", 0.9),
                             ecfg.get("nms_threshold", 0.3), ecfg.get("detect_max_side", 640))
    if kind == "haar":
        return HaarDetector(model_path(models_dir, "haar_face"), model_path(models_dir, "haar_eye"),
                            ecfg.get("haar_scale_factor", 1.1), ecfg.get("haar_min_neighbors", 5),
                            ecfg.get("min_face_px", 30))
    raise ValueError(f"emotion.detector must be yunet, mediapipe, haar, ultraface, retinaface or yoloface, not {kind!r}")


def eye_angle(face: Face) -> float:
    """Degrees to rotate (counter-clockwise, OpenCV's convention) so the eyes are level."""
    (lx, ly), (rx, ry) = face.eyes
    return math.degrees(math.atan2(ry - ly, rx - lx))


def face_crop(img: np.ndarray, face: Face, expand_percentage: int = 0, align: bool = True) -> np.ndarray:
    """The face region the emotion model reads (BGR, uint8). expand_percentage grows the box the way
    DeepFace.analyze does. With align and both eyes known, the region is rotated about the face centre
    so the eyes are level, like DeepFace.analyze(align=True); the rotation is done on a margin around
    the face, so the corners of the crop are image, not black fill, wherever the frame allows."""
    import cv2

    height, width = img.shape[:2]
    x, y, w, h = face.box
    if expand_percentage > 0:
        ew, eh = w + int(w * expand_percentage / 100), h + int(h * expand_percentage / 100)
        x, y = max(0, x - int((ew - w) / 2)), max(0, y - int((eh - h) / 2))
        w, h = min(width - x, ew), min(height - y, eh)
    if not align or face.eyes is None:
        return img[y:y + h, x:x + w].copy()
    cx, cy, half = x + w / 2, y + h / 2, max(w, h)
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(width, cx + half)), int(min(height, cy + half))
    region = img[y0:y1, x0:x1]
    m = cv2.getRotationMatrix2D((cx - x0, cy - y0), eye_angle(face), 1.0)
    rot = cv2.warpAffine(region, m, (region.shape[1], region.shape[0]), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    fx, fy = int(round(cx - x0 - w / 2)), int(round(cy - y0 - h / 2))
    return rot[max(0, fy):fy + h, max(0, fx):fx + w].copy()
