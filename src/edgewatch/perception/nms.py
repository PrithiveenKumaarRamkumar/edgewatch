"""Decoding of detector outputs, with no OpenCV or Hailo dependency (unit-testable anywhere).

Hailo HEFs from the Model Zoo run NMS on the chip. Depending on the HailoRT version and
output format, `bindings.output().get_buffer()` comes back as:
  * a list with one (N, 5) array per class: [y_min, x_min, y_max, x_max, score] (Picamera2's examples)
  * a dense (num_classes, max_boxes, 5) array
  * a flat float array in "NMS by class" layout: per class, a count followed by count * 5 values
  * an (N, 6) array of [y_min, x_min, y_max, x_max, score, class_id] ("NMS by score")
`parse_hailo_nms` accepts all of them. Coordinates are normalized to the model input.
"""
from __future__ import annotations

import numpy as np

# (class_id, score, y_min, x_min, y_max, x_max), coordinates normalized to [0, 1]
NmsBox = tuple[int, float, float, float, float, float]


def parse_hailo_nms(output, num_classes: int | None = None, score_threshold: float = 0.0) -> list[NmsBox]:
    if isinstance(output, dict):
        if len(output) != 1:
            raise ValueError(f"expected one NMS output, got {list(output)}; is this HEF compiled with NMS?")
        output = next(iter(output.values()))
    # a batch of one
    if isinstance(output, (list, tuple)) and len(output) == 1 and _is_batch_wrapper(output[0]):
        output = output[0]

    boxes: list[NmsBox] = []
    if isinstance(output, (list, tuple)):
        for cls, dets in enumerate(output):
            arr = np.asarray(dets, dtype=np.float32).reshape(-1, 5) if np.size(dets) else np.zeros((0, 5), np.float32)
            boxes += _rows(cls, arr, score_threshold)
        return boxes

    arr = np.asarray(output, dtype=np.float32)
    while arr.ndim > 1 and arr.shape[0] == 1 and arr.ndim != 2:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 5:
        for cls in range(arr.shape[0]):
            boxes += _rows(cls, arr[cls], score_threshold)
        return boxes
    if arr.ndim == 2 and arr.shape[1] == 6:
        for y0, x0, y1, x1, score, cls in arr:
            if score >= score_threshold and score > 0:
                boxes.append((int(cls), float(score), float(y0), float(x0), float(y1), float(x1)))
        return boxes
    if arr.ndim == 2 and arr.shape[1] == 5 and num_classes in (None, 1):
        return _rows(0, arr, score_threshold)
    if arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1):
        return _parse_packed(arr.reshape(-1), num_classes, score_threshold)
    raise ValueError(f"unrecognized NMS output shape {arr.shape}")


def _is_batch_wrapper(x) -> bool:
    """True when x looks like a whole per-class list (so the outer list is a batch of one)."""
    return isinstance(x, (list, tuple)) and len(x) > 1 and all(np.ndim(d) in (1, 2) or np.size(d) == 0 for d in x)


def _rows(cls: int, arr: np.ndarray, thr: float) -> list[NmsBox]:
    out = []
    for y0, x0, y1, x1, score in arr.reshape(-1, 5):
        if score >= thr and score > 0:
            out.append((cls, float(score), float(y0), float(x0), float(y1), float(x1)))
    return out


def _parse_packed(flat: np.ndarray, num_classes: int | None, thr: float) -> list[NmsBox]:
    boxes: list[NmsBox] = []
    i, cls = 0, 0
    n = len(flat)
    while i < n and (num_classes is None or cls < num_classes):
        count = flat[i]
        if count < 0 or count != int(count) or i + 1 + int(count) * 5 > n:
            if num_classes is None:
                break  # reached padding
            raise ValueError(f"corrupt NMS buffer at class {cls}: count={count}")
        count = int(count)
        i += 1
        if count:
            boxes += _rows(cls, flat[i:i + count * 5], thr)
            i += count * 5
        cls += 1
    return boxes


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy NMS over xyxy boxes; returns kept indices sorted by score."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def decode_yolo_raw(output: np.ndarray, conf_threshold: float, iou_threshold: float, num_classes: int = 80):
    """Ultralytics YOLOv8/YOLO11 head output, (1, 4+nc, N) or (1, N, 4+nc), boxes as cx, cy, w, h
    in input pixels. Returns (boxes_xyxy, scores, class_ids) after class-aware NMS."""
    a = np.squeeze(np.asarray(output, dtype=np.float32))
    if a.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape {np.shape(output)}")
    if a.shape[0] == 4 + num_classes and a.shape[1] != 4 + num_classes:
        a = a.T
    cls_scores = a[:, 4:4 + num_classes]
    cls_ids = cls_scores.argmax(axis=1)
    scores = cls_scores[np.arange(len(a)), cls_ids]
    m = scores >= conf_threshold
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    a, scores, cls_ids = a[m], scores[m], cls_ids[m]
    cx, cy, w, h = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    # class-aware NMS: shift each class far apart so boxes of different classes never overlap
    offset = (cls_ids.astype(np.float32) * 4096.0)[:, None]
    keep = nms_numpy(boxes + offset, scores, iou_threshold)
    return boxes[keep], scores[keep], cls_ids[keep]
