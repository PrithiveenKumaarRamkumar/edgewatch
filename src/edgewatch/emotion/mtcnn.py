"""MTCNN face detector with 5 landmarks, on ONNX Runtime (no TensorFlow, no PyTorch).

Adapted from deepface 0.0.104's onnx MtCnn backend (deepface/models/face_detection/onnx/MtCnn.py,
MIT License, Copyright (c) 2019 Sefik Ilkin Serengil), itself a NumPy port of the pipeline of
timesler/facenet-pytorch. The P-, R- and O-Net graphs are the ones deepface publishes; their weights
are those of ipazc/mtcnn. Changes: edgewatch's ONNX session setup, and boxes/points returned directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

URLS = {
    name: [f"https://github.com/serengil/deepface_models/releases/download/v1.0/{name}",
           f"https://huggingface.co/serengil/deepface/resolve/main/{name}"]
    for name in ("mtcnn_pnet.onnx", "mtcnn_rnet.onnx", "mtcnn_onet.onnx")}
MIN_FACE_SIZE = 20
THRESHOLDS = (0.6, 0.7, 0.7)
FACTOR = 0.709
BATCH_SIZE = 512


class MTCNN:
    def __init__(self, models_dir: str | Path, threads: int = 1, min_face: int = MIN_FACE_SIZE):
        from .. import winrt

        ort = winrt.import_onnxruntime()
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = int(threads or 1), 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        d = Path(models_dir)
        self.pnet, self.rnet, self.onet = (ort.InferenceSession(str(d / n), so, providers=["CPUExecutionProvider"])
                                           for n in URLS)
        self.min_face = int(min_face)

    def detect(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> boxes (n, 5: x1, y1, x2, y2, score), points (n, 5, 2: eyes, nose, mouth corners), largest first."""
        img = img_bgr[:, :, ::-1].astype(np.float32)
        h, w = img.shape[:2]
        none = np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        boxes_list = []
        for scale in scale_pyramid(h, w, self.min_face):
            im = area_resize(img, int(h * scale + 1), int(w * scale + 1))
            reg, probs = self.pnet.run(None, {"input": normalize(im)[None]})
            b = generate_bounding_box(reg[0], probs[0, 1], scale, THRESHOLDS[0])
            boxes_list.append(b[nms(b[:, :4], b[:, 4], 0.5)])
        if not boxes_list:
            return none
        boxes = np.concatenate(boxes_list, axis=0)
        boxes = boxes[nms(boxes[:, :4], boxes[:, 4], 0.7)]
        rw, rh = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        boxes = rerec(np.stack([boxes[:, 0] + boxes[:, 5] * rw, boxes[:, 1] + boxes[:, 6] * rh,
                                boxes[:, 2] + boxes[:, 7] * rw, boxes[:, 3] + boxes[:, 8] * rh, boxes[:, 4]], axis=1))
        boxes, im = crop_candidates(img, boxes, 24)
        if len(boxes) == 0:
            return none
        reg, probs = run_in_batches(self.rnet, normalize(im))
        ok = probs[:, 1] > THRESHOLDS[1]
        boxes = np.concatenate([boxes[ok, :4], probs[ok, 1:2]], axis=1)
        reg = reg[ok]
        pick = nms(boxes[:, :4], boxes[:, 4], 0.7)
        boxes = rerec(bbreg(boxes[pick], reg[pick]))
        boxes, im = crop_candidates(img, boxes, 48)
        if len(boxes) == 0:
            return none
        reg, lms, probs = run_in_batches(self.onet, normalize(im))
        ok = probs[:, 1] > THRESHOLDS[2]
        boxes = np.concatenate([boxes[ok, :4], probs[ok, 1:2]], axis=1)
        reg, lms = reg[ok], lms[ok]
        wi, hi = boxes[:, 2:3] - boxes[:, 0:1] + 1, boxes[:, 3:4] - boxes[:, 1:2] + 1
        points = np.stack([wi * lms[:, :5] + boxes[:, 0:1] - 1, hi * lms[:, 5:10] + boxes[:, 1:2] - 1], axis=2)
        boxes = bbreg(boxes, reg)
        pick = nms_min(boxes[:, :4], boxes[:, 4], 0.7)
        boxes, points = boxes[pick], points[pick]
        order = np.argsort((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[::-1]
        return boxes[order], points[order]


def scale_pyramid(h, w, min_face=MIN_FACE_SIZE):
    m = 12.0 / min_face
    minl, scales, scale = min(h, w) * m, [], m
    while minl >= 12:
        scales.append(scale)
        scale, minl = scale * FACTOR, minl * FACTOR
    return scales


def normalize(img):
    return ((img - 127.5) * 0.0078125).astype(np.float32)


def area_resize(img, out_h, out_w):
    """Adaptive average pooling, as torch's area interpolation (cv2's INTER_AREA weighs bin edges differently)."""
    h, w, c = img.shape
    out = pool_rows(img.astype(np.float32, copy=False).reshape(h, w * c), out_h)
    out = out.reshape(out_h, w, c).transpose(1, 0, 2).reshape(w, out_h * c)
    out = pool_rows(out, out_w)
    return np.ascontiguousarray(out.reshape(out_w, out_h, c).transpose(1, 0, 2))


def pool_rows(img, out_size):
    in_size = img.shape[0]
    idx = np.arange(out_size)
    start = (idx * in_size) // out_size
    end = -((-(idx + 1) * in_size) // out_size)
    lengths = end - start
    sums = img[start]
    for k in range(1, int(lengths.max())):
        if lengths.min() > k:
            sums += img[start + k]
        else:
            bins = np.nonzero(lengths > k)[0]
            sums[bins] += img[start[bins] + k]
    return sums / lengths[:, None].astype(np.float32)


def generate_bounding_box(reg, probs, scale, threshold):
    ys, xs = np.nonzero(probs >= threshold)
    score = probs[ys, xs]
    reg = reg[:, ys, xs].T
    bb = np.stack([xs, ys], axis=1).astype(np.float32)
    q1, q2 = np.floor((2 * bb + 1) / scale), np.floor((2 * bb + 12) / scale)
    return np.concatenate([q1, q2, score[:, None], reg], axis=1).astype(np.float32)


def nms(boxes, scores, threshold):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area, order, keep = (x2 - x1) * (y2 - y1), np.argsort(-scores, kind="stable"), []
    while order.size > 0:
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter) <= threshold]
    return np.array(keep, dtype=np.int64)


def nms_min(boxes, scores, threshold):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    area, order, keep = (x2 - x1 + 1) * (y2 - y1 + 1), np.argsort(scores), []
    while order.size > 0:
        i, rest = order[-1], order[:-1]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + 1)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + 1)
        order = rest[(w * h) / np.minimum(area[i], area[rest]) <= threshold]
    return np.array(keep, dtype=np.int64)


def bbreg(boxes, reg):
    boxes = boxes.copy()
    w, h = boxes[:, 2] - boxes[:, 0] + 1, boxes[:, 3] - boxes[:, 1] + 1
    boxes[:, 0] += reg[:, 0] * w
    boxes[:, 1] += reg[:, 1] * h
    boxes[:, 2] += reg[:, 2] * w
    boxes[:, 3] += reg[:, 3] * h
    return boxes


def rerec(boxes):
    boxes = boxes.copy()
    h, w = boxes[:, 3] - boxes[:, 1], boxes[:, 2] - boxes[:, 0]
    side = np.maximum(w, h)
    boxes[:, 0] = boxes[:, 0] + w * 0.5 - side * 0.5
    boxes[:, 1] = boxes[:, 1] + h * 0.5 - side * 0.5
    boxes[:, 2], boxes[:, 3] = boxes[:, 0] + side, boxes[:, 1] + side
    return boxes


def crop_candidates(img, boxes, size):
    h, w = img.shape[:2]
    c = np.trunc(boxes[:, :4]).astype(np.int64)
    x, y = np.maximum(c[:, 0], 1), np.maximum(c[:, 1], 1)
    ex, ey = np.minimum(c[:, 2], w), np.minimum(c[:, 3], h)
    valid = (ey > y - 1) & (ex > x - 1)
    crops = [area_resize(img[y[k] - 1:ey[k], x[k] - 1:ex[k]], size, size) for k in np.nonzero(valid)[0]]
    if not crops:
        return boxes[:0], np.zeros((0, size, size, 3), np.float32)
    return boxes[valid], np.stack(crops)


def run_in_batches(session, im):
    outs = [session.run(None, {"input": im[i:i + BATCH_SIZE]}) for i in range(0, len(im), BATCH_SIZE)]
    return [np.concatenate(o, axis=0) for o in zip(*outs)]
