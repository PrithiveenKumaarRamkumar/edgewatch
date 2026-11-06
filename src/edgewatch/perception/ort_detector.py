"""CPU detector on ONNX Runtime: the same YOLOv8n ONNX as the OpenCV fallback, about 30% faster on
the dev laptop (51 vs 71 ms per frame), and the default for CPU-only machines."""
from __future__ import annotations

import time

import numpy as np

from ..winrt import import_onnxruntime
from .base import COCO_CLASSES, Detection, DetectResult, letterbox, unletterbox
from .nms import decode_yolo_raw


class OrtDetector:
    name = "ort"

    def __init__(self, onnx_path, score_threshold: float = 0.45, iou_threshold: float = 0.5, classes=("person",),
                 labels=COCO_CLASSES, threads: int | None = None, spinning: bool = False):
        ort = import_onnxruntime()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        # spinning halves latency when the detector is alone (51 vs 111 ms, 4 threads) but steals cores from a VLM
        opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if spinning else "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.input_shape = (h if isinstance(h, int) else 640, w if isinstance(w, int) else 640, 3)
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self.labels = list(labels)
        self.keep = {self.labels.index(c) for c in classes} if classes else None
        self.model_name = str(onnx_path).replace("\\", "/").rsplit("/", 1)[-1]
        self.arch = "cpu"

    def detect(self, image_bgr: np.ndarray) -> DetectResult:
        import cv2

        t0 = time.perf_counter()
        ih, iw = self.input_shape[:2]
        lb, scale, pad = letterbox(image_bgr, (iw, ih))
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        t1 = time.perf_counter()
        out = self.sess.run(None, {self.input_name: x})[0]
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
