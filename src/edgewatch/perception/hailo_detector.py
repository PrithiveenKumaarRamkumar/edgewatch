"""YOLO-nano on a Hailo NPU (AI HAT+ / AI Kit: Hailo-8/8L, AI HAT+ 2: Hailo-10H).

The inference calls mirror Picamera2's reference helper (picamera2/devices/hailo/hailo.py):
VDevice with round-robin scheduling, InferModel with FLOAT32 outputs, run_async + callback.
A shared VDevice group id lets a Hailo-10H VLM run on the same chip.
"""
from __future__ import annotations

import subprocess
import time
from concurrent.futures import Future
from functools import partial

import numpy as np

from .base import COCO_CLASSES, Detection, DetectResult, letterbox, unletterbox
from .nms import parse_hailo_nms


def hailo_architecture() -> str | None:
    """'HAILO8', 'HAILO8L' or 'HAILO10H' from `hailortcli fw-control identify`, or None."""
    try:
        out = subprocess.run(["hailortcli", "fw-control", "identify"], capture_output=True, text=True,
                             timeout=10, check=True).stdout
    except Exception:
        return None
    for line in out.splitlines():
        if "Device Architecture:" in line:
            return line.split(":", 1)[1].strip().upper()
    return None


def hailo_available() -> bool:
    try:
        import hailo_platform  # noqa: F401
    except Exception:
        return False
    return True


class HailoDetector:
    name = "hailo"

    def __init__(self, hef_path, score_threshold: float = 0.45, classes=("person",), labels=COCO_CLASSES,
                 group_id: str | None = "SHARED", timeout_ms: int = 2000):
        import cv2
        from hailo_platform import HEF, FormatType, HailoSchedulingAlgorithm, VDevice

        self._cv2 = cv2
        self.hef_path = str(hef_path)
        self.score_threshold = float(score_threshold)
        self.labels = list(labels)
        self.keep = {self.labels.index(c) for c in classes} if classes else None
        self.timeout_ms = int(timeout_ms)

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        if group_id:
            params.group_id = group_id
        self._vdevice = VDevice(params)
        hef = HEF(self.hef_path)
        in_info = hef.get_input_vstream_infos()[0]
        self.input_shape = tuple(int(v) for v in in_info.shape)  # (h, w, c)
        self._infer_model = self._vdevice.create_infer_model(self.hef_path)
        self._infer_model.set_batch_size(1)
        self._infer_model.input().set_format_type(in_info.format.type)
        self.nms_threshold_set = False
        for out in self._infer_model.outputs:
            out.set_format_type(FormatType.FLOAT32)
            # Model Zoo HEFs filter at ~0.2 on the chip; lower it so weak boxes of a fallen person survive
            if hasattr(out, "set_nms_score_threshold"):
                try:
                    out.set_nms_score_threshold(float(score_threshold))
                    self.nms_threshold_set = True
                except Exception:
                    pass
        self._output_names = list(self._infer_model.output_names)
        self._configured = self._infer_model.configure()
        self.arch = hailo_architecture()
        self.model_name = self.hef_path.replace("\\", "/").rsplit("/", 1)[-1]

    def _callback(self, completion_info, bindings, future: Future):
        if completion_info.exception:
            future.set_exception(completion_info.exception)
            return
        if len(self._output_names) == 1:
            future.set_result(bindings.output().get_buffer())
        else:
            future.set_result({n: bindings.output(n).get_buffer() for n in self._output_names})

    def infer_raw(self, rgb: np.ndarray):
        buffers = {n: np.empty(self._infer_model.output(n).shape, dtype=np.float32) for n in self._output_names}
        bindings = self._configured.create_bindings(output_buffers=buffers)
        bindings.input().set_buffer(np.ascontiguousarray(rgb))
        future: Future = Future()
        self._configured.wait_for_async_ready(timeout_ms=self.timeout_ms)
        self._configured.run_async([bindings], partial(self._callback, bindings=bindings, future=future))
        return future.result(timeout=self.timeout_ms / 1000.0)

    def detect(self, image_bgr: np.ndarray) -> DetectResult:
        cv2 = self._cv2
        t0 = time.perf_counter()
        ih, iw = self.input_shape[:2]
        lb, scale, pad = letterbox(image_bgr, (iw, ih))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        raw = self.infer_raw(rgb)
        t2 = time.perf_counter()
        sh, sw = image_bgr.shape[:2]
        dets = []
        for cls, score, y0, x0, y1, x1 in parse_hailo_nms(raw, len(self.labels), self.score_threshold):
            if self.keep is not None and cls not in self.keep:
                continue
            box = unletterbox((x0 * iw, y0 * ih, x1 * iw, y1 * ih), scale, pad, sw, sh)
            label = self.labels[cls] if 0 <= cls < len(self.labels) else str(cls)
            dets.append(Detection(label, score, box, cls))
        t3 = time.perf_counter()
        return DetectResult(dets, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)

    def close(self) -> None:
        try:
            del self._configured
        finally:
            self._vdevice.release()
