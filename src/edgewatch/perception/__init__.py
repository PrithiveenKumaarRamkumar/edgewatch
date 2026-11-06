"""Real-time perception: YOLO-nano detectors (Hailo NPU or CPU) and tracking."""
from __future__ import annotations

from pathlib import Path

from .base import COCO_CLASSES, Detection, DetectResult, letterbox
from .tracker import IoUTracker, Track

__all__ = ["COCO_CLASSES", "Detection", "DetectResult", "IoUTracker", "Track", "letterbox", "make_detector",
           "default_hef_path"]

_ARCH_DIRS = {"HAILO8": "hailo8", "HAILO8L": "hailo8l", "HAILO10H": "hailo10h"}


def default_hef_path(settings, model: str, arch: str | None) -> Path:
    sub = _ARCH_DIRS.get((arch or "").upper(), (arch or "unknown").lower())
    return settings.path(f"models/hailo/{sub}/{model}.hef")


def make_detector(cfg: dict, settings):
    """Build the detector named by cfg['backend']: hailo | ort | opencv, or auto (Hailo when the runtime
    and a HEF exist, else ONNX Runtime on the CPU, else OpenCV DNN)."""
    backend = cfg.get("backend", "auto")
    classes = cfg.get("classes") or None
    # the detector reports down to the low threshold; the tracker decides what each tier may do
    thr = min(cfg.get("score_threshold", 0.45), cfg.get("low_score_threshold", cfg.get("score_threshold", 0.45)))
    if backend in ("auto", "hailo"):
        from .hailo_detector import HailoDetector, hailo_architecture, hailo_available

        if hailo_available():
            arch = hailo_architecture()
            hef = settings.path(cfg.get("hef")) if cfg.get("hef") else default_hef_path(settings, cfg.get("model", "yolov8n"), arch)
            if hef.exists():
                return HailoDetector(hef, thr, classes, group_id=cfg.get("hailo_group_id", "SHARED"))
            if backend == "hailo":
                raise FileNotFoundError(f"HEF not found: {hef} (run `edgewatch models download-hef`)")
        elif backend == "hailo":
            raise RuntimeError("hailo_platform is not importable: install hailo-all / hailo-h10-all and use a "
                               "--system-site-packages venv")
    onnx = settings.path(cfg.get("onnx", "models/yolo/yolov8n.onnx"))
    if not onnx.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx} (run `edgewatch models download-onnx`)")
    if backend in ("auto", "ort"):
        try:
            from .ort_detector import OrtDetector

            return OrtDetector(onnx, score_threshold=thr, classes=classes, threads=cfg.get("threads"),
                               spinning=bool(cfg.get("ort_spinning", False)))
        except ImportError:
            if backend == "ort":
                raise
    from .cv_detector import OpenCVDetector

    return OpenCVDetector(onnx, score_threshold=thr, classes=classes, threads=cfg.get("threads"))
