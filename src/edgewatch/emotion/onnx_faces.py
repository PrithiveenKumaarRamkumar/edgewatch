"""Face detectors that run on ONNX Runtime: UltraFace RFB-320, RetinaFace MobileNet0.25 and YOLOv8n-face.

Each has `name`, `detect(img) -> list[Face]` (boxes in frame pixels) and `input_scale(h, w)`, the x-scale
of the image the model reads relative to the frame (face widths are binned in the detector's own pixels).
The decoders follow Linzaer's run_video_face_detect_onnx.py (UltraFace), yakhyo/retinaface-pytorch's
onnx_inference.py and config.py (RetinaFace) and the Ultralytics YOLOv8-pose head (YOLO-face).
Real-file signatures (2026-11-11):
  version-RFB-320.onnx          input (1,3,240,320) -> scores (1,4420,2), boxes (1,4420,4)
  retinaface_mv1_0.25.onnx      input (batch,3,h,w) dynamic -> loc (b,N,4), conf (b,N,2) already softmaxed
                                (a Softmax node ends the graph), landmarks (b,N,10)
  yolov8n-face-lindevs.onnx     input (1,3,640,640) -> output0 (1,5,8400): cx, cy, w, h, score; no keypoints
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..perception.base import letterbox, unletterbox
from ..perception.nms import nms_numpy
from .classifier import ort_session
from .faces import Face, _clip, order_landmarks


def _face(box_xyxy, score: float, points, width: int, height: int) -> Face | None:
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    box = _clip(x0, y0, x1 - x0, y1 - y0, width, height)
    if box[2] <= 0 or box[3] <= 0:
        return None
    if points is None:
        return Face(box, float(score))
    lm = order_landmarks(points)
    return Face(box, float(score), (lm[0], lm[1]), lm)


def _require(path: str | Path) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing: python -m edgewatch emotion install --catalog")
    return Path(path)


class UltraFaceDetector:
    """Linzaer's Ultra-Light face detector (RFB-320, MIT): a fixed 320x240 input, boxes without landmarks."""

    name = "ultraface"
    size = (320, 240)

    def __init__(self, path: str | Path, score_threshold: float = 0.7, nms_threshold: float = 0.3, threads: int = 2):
        import cv2

        self._cv2 = cv2
        self.score_threshold, self.nms_threshold = float(score_threshold), float(nms_threshold)
        self.session = ort_session(_require(path), threads)
        self.input_name = self.session.get_inputs()[0].name

    def input_scale(self, h: int, w: int) -> float:
        return self.size[0] / w

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        rgb = self._cv2.cvtColor(self._cv2.resize(img, self.size), self._cv2.COLOR_BGR2RGB)
        x = ((rgb.astype(np.float32) - 127.0) / 128.0).transpose(2, 0, 1)[None]
        scores, boxes = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})
        scores, boxes = scores[0, :, 1], boxes[0]
        keep = scores > self.score_threshold
        scores, boxes = scores[keep], boxes[keep]
        faces = []
        for i in nms_numpy(boxes, scores, self.nms_threshold):
            f = _face(boxes[i] * np.array([w, h, w, h]), scores[i], None, w, h)
            if f:
                faces.append(f)
        return faces


def retinaface_priors(height: int, width: int, min_sizes=((16, 32), (64, 128), (256, 512)),
                      steps=(8, 16, 32)) -> np.ndarray:
    """The anchors, rows [cx, cy, w, h] normalised: per step, per cell (row-major), per min size."""
    rows = []
    for step, sizes in zip(steps, min_sizes):
        for i in range(math.ceil(height / step)):
            for j in range(math.ceil(width / step)):
                for m in sizes:
                    rows.append(((j + 0.5) * step / width, (i + 0.5) * step / height, m / width, m / height))
    return np.asarray(rows, np.float32)


def decode_retinaface(loc, landm, priors, width: int, height: int, variance=(0.1, 0.2)):
    """(boxes xyxy in pixels (N, 4), landmarks in pixels (N, 5, 2)) from the raw offsets."""
    loc, landm, p = (np.asarray(a, np.float32) for a in (loc, landm, priors))
    centre = p[:, :2] + loc[:, :2] * variance[0] * p[:, 2:]
    size = p[:, 2:] * np.exp(loc[:, 2:] * variance[1])
    scale = np.array([width, height], np.float32)
    boxes = np.concatenate([(centre - size / 2) * scale, (centre + size / 2) * scale], 1)
    points = np.stack([p[:, :2] + landm[:, 2 * k:2 * k + 2] * variance[0] * p[:, 2:] for k in range(5)], 1)
    return boxes, points * scale


class RetinaFaceDetector:
    """RetinaFace with a MobileNet0.25 backbone (yakhyo/retinaface-pytorch, MIT): box, score and five landmarks."""

    name = "retinaface"

    def __init__(self, path: str | Path, score_threshold: float = 0.6, nms_threshold: float = 0.4,
                 max_side: int = 640, threads: int = 2):
        import cv2

        self._cv2 = cv2
        self.score_threshold, self.nms_threshold = float(score_threshold), float(nms_threshold)
        self.max_side = int(max_side)
        self.session = ort_session(_require(path), threads)
        self.input_name = self.session.get_inputs()[0].name

    def _size(self, h: int, w: int) -> tuple[int, int]:
        """The model's input (w, h): at most max_side on the long side, each side a multiple of 32 so every
        stride gives whole cells and the output count matches the priors."""
        r = min(1.0, self.max_side / max(h, w))
        return max(32, math.ceil(w * r / 32) * 32), max(32, math.ceil(h * r / 32) * 32)

    def input_scale(self, h: int, w: int) -> float:
        return self._size(h, w)[0] / w

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        sw, sh = self._size(h, w)
        x = (self._cv2.resize(img, (sw, sh)).astype(np.float32) - np.array([104.0, 117.0, 123.0], np.float32)).transpose(2, 0, 1)[None]
        loc, conf, landm = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})
        boxes, points = decode_retinaface(loc[0], landm[0], retinaface_priors(sh, sw), sw, sh)
        scores = conf[0, :, 1]  # the exported graph ends in a Softmax: rows already sum to 1
        keep = scores > self.score_threshold
        boxes, points, scores = boxes[keep], points[keep], scores[keep]
        sx, sy = w / sw, h / sh
        faces = []
        for i in nms_numpy(boxes, scores, self.nms_threshold):
            f = _face(boxes[i] * [sx, sy, sx, sy], scores[i], points[i] * [sx, sy], w, h)
            if f:
                faces.append(f)
        return faces


def decode_yoloface(out, scale: float, pad, src_w: int, src_h: int, score_threshold: float,
                    nms_threshold: float) -> list[Face]:
    """Faces from a YOLOv8 face head: (1, 5 or 20, N) rows cx, cy, w, h, score, then (x, y, conf) x 5, in
    letterboxed pixels. Boxes and keypoints go back to frame pixels with the letterbox's scale and pad."""
    a = np.asarray(out, np.float32)[0]
    if a.shape[0] not in (5, 20) and a.shape[1] in (5, 20):
        a = a.T  # an (N, C) layout
    keep = a[4] > score_threshold
    a = a[:, keep]
    scores = a[4]
    cx, cy, bw, bh = a[0], a[1], a[2], a[3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    faces = []
    for i in nms_numpy(boxes, scores, nms_threshold):
        points = None
        if a.shape[0] >= 20:
            points = (a[5:20, i].reshape(5, 3)[:, :2] - np.asarray(pad, np.float32)) / scale
        f = _face(unletterbox(boxes[i], scale, pad, src_w, src_h), scores[i], points, src_w, src_h)
        if f:
            faces.append(f)
    return faces


class YoloFaceDetector:
    """YOLOv8n-face (lindevs export; the file is MIT-labelled, Ultralytics claims AGPL-3.0)."""

    name = "yoloface"

    def __init__(self, path: str | Path, score_threshold: float = 0.5, nms_threshold: float = 0.45,
                 max_side: int = 640, threads: int = 2):
        self.score_threshold, self.nms_threshold = float(score_threshold), float(nms_threshold)
        self.session = ort_session(_require(path), threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        hw = inp.shape[2:4]
        if all(isinstance(d, int) for d in hw):
            self.size = (int(hw[1]), int(hw[0]))  # a fixed input: detect_max_side does not apply
        else:
            side = math.ceil(int(max_side) / 32) * 32
            self.size = (side, side)

    def input_scale(self, h: int, w: int) -> float:
        return min(self.size[0] / w, self.size[1] / h)

    def detect(self, img: np.ndarray) -> list[Face]:
        h, w = img.shape[:2]
        boxed, scale, pad = letterbox(img, self.size)
        x = boxed[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
        return decode_yoloface(out, scale, pad, w, h, self.score_threshold, self.nms_threshold)
