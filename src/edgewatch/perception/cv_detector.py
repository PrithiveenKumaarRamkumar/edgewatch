"""CPU fallback: the same YOLOv8n weights as the HEF, as ONNX through OpenCV DNN.

Used on the dev laptop (no Hailo) and in the benchmark as the float baseline for the
Hailo INT8 build. Needs no onnxruntime.
"""
from __future__ import annotations

import time

import numpy as np

from .base import COCO_CLASSES, Detection, DetectResult, letterbox, unletterbox
from .nms import decode_yolo_raw


class OpenCVDetector:
    name = "opencv"

    def __init__(self, onnx_path, input_size: int = 640, score_threshold: float = 0.45, iou_threshold: float = 0.5,
                 classes=("person",), labels=COCO_CLASSES, threads: int | None = None):
        import cv2

        self._cv2 = cv2
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        if threads:
            cv2.setNumThreads(int(threads))
        self.input_shape = (input_size, input_size, 3)
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self.labels = list(labels)
        self.keep = {self.labels.index(c) for c in classes} if classes else None
        self.model_name = str(onnx_path).replace("\\", "/").rsplit("/", 1)[-1]
        self.arch = "cpu"

    def detect(self, image_bgr: np.ndarray) -> DetectResult:
        cv2 = self._cv2
        t0 = time.perf_counter()
        s = self.input_shape[0]
        lb, scale, pad = letterbox(image_bgr, (s, s))
        blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (s, s), swapRB=True, crop=False)
        t1 = time.perf_counter()
        self.net.setInput(blob)
        out = self.net.forward()
        t2 = time.perf_counter()
        boxes, scores, cls_ids = decode_yolo_raw(out, self.score_threshold, self.iou_threshold, len(self.labels))
        sh, sw = image_bgr.shape[:2]
        dets = []
        for box, score, cls in zip(boxes, scores, cls_ids):
            cls = int(cls)
            if self.keep is not None and cls not in self.keep:
                continue
            dets.append(Detection(self.labels[cls], float(score), unletterbox(box, scale, pad, sw, sh), cls))
        t3 = time.perf_counter()
        return DetectResult(dets, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)

    def close(self) -> None:
        pass
