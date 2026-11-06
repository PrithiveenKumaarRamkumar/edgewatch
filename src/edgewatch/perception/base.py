"""Detection types and shared preprocessing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in source-frame pixels
    cls_id: int = -1

    @property
    def w(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def h(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def aspect(self) -> float:
        """Width over height: > 1 means wider than tall (lying or crouched)."""
        return self.w / self.h if self.h > 0 else 0.0


@dataclass
class DetectResult:
    detections: list[Detection] = field(default_factory=list)
    pre_ms: float = 0.0
    infer_ms: float = 0.0
    post_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.pre_ms + self.infer_ms + self.post_ms


def letterbox(img: np.ndarray, size: tuple[int, int], color: int = 114):
    """Resize keeping aspect ratio and pad to size (w, h). Returns (image, scale, (pad_x, pad_y))."""
    import cv2

    tw, th = size
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
    out = np.full((th, tw, 3), color, dtype=img.dtype)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def unletterbox(box_xyxy, scale: float, pad: tuple[int, int], src_w: int, src_h: int):
    """Map a box from letterboxed-input pixels back to source pixels, clipped to the frame."""
    x1, y1, x2, y2 = box_xyxy
    px, py = pad
    x1, x2 = (x1 - px) / scale, (x2 - px) / scale
    y1, y2 = (y1 - py) / scale, (y2 - py) / scale
    return (min(max(x1, 0.0), src_w), min(max(y1, 0.0), src_h), min(max(x2, 0.0), src_w), min(max(y2, 0.0), src_h))
