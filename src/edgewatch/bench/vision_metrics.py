"""Scoring for the IRO vision benchmark: classification accuracy and score quality."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from edgewatch.bench.vision_data import FerData
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS


def to_label_set(probs, model_labels, target) -> np.ndarray:
    """Reorder columns into `target`, drop labels outside it, renormalise the rows."""
    model_labels = tuple(model_labels)
    missing = [t for t in target if t not in model_labels]
    if missing:
        raise ValueError(f"model lacks target label(s) {missing}; has {list(model_labels)}")
    probs = np.asarray(probs, dtype=np.float64)
    out = probs[:, [model_labels.index(t) for t in target]]
    total = out.sum(axis=1, keepdims=True)
    return np.divide(out, total, out=np.full_like(out, 1.0 / out.shape[1]), where=total > 0)


def classification_metrics(y, probs, labels, bins: int = 15) -> dict:
    y = np.asarray(y, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    k = len(labels)
    n = len(y)
    pred = probs.argmax(axis=1)
    conf = np.zeros((k, k), dtype=np.int64)
    np.add.at(conf, (y, pred), 1)

    support = conf.sum(axis=1)
    predicted = conf.sum(axis=0)
    tp = np.diag(conf).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    has = support > 0

    top = probs.max(axis=1)
    safe = np.where(probs > 0, probs, 1.0)           # 0 * ln 0 -> 0
    entropy = -(probs * np.log(safe)).sum(axis=1) / np.log(k)

    correct = pred == y
    idx = np.minimum((top * bins).astype(np.int64), bins - 1)   # top bin closed on the right
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - top[m].mean())

    return {
        "n": int(n),
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1[has].mean()),
        "per_class_recall": {lab: (float(recall[i]) if has[i] else None) for i, lab in enumerate(labels)},
        "confusion": conf.tolist(),
        "mean_top_p": float(top.mean()),
        "mean_norm_entropy": float(entropy.mean()),
        "ece": float(ece),
    }


def score_fer2013(probs, model_labels, data: FerData, rows) -> dict:
    """Score against the original 7 labels; probs[i] belongs to rows[i]."""
    rows = np.asarray(rows)
    p = to_label_set(probs, model_labels, EMOTIONS)
    return classification_metrics(data.fer_label[rows], p, EMOTIONS)


def score_ferplus(probs, model_labels, data: FerData, rows) -> dict:
    """Score against FER+ majority labels on one basis common to every model: the rows FER+ kept that are not
    contempt, over the 7 EMOTIONS classes. An 8-class model's contempt column is dropped and its rows renormalised,
    so 7- and 8-class models are scored, and ranked, on the same rows and classes."""
    rows = np.asarray(rows)
    probs = np.asarray(probs)
    fp = data.ferplus_label[rows].astype(np.int64)
    keep = (fp >= 0) & (fp != FERPLUS_LABELS.index("contempt"))
    y = np.array([EMOTIONS.index(FERPLUS_LABELS[i]) for i in fp[keep]], dtype=np.int64)
    return classification_metrics(y, to_label_set(probs[keep], model_labels, EMOTIONS), EMOTIONS)


def score_ferplus8(probs, model_labels, data: FerData, rows) -> dict:
    """An 8-class model's full FER+ figures: every row FER+ kept, over the 8 FERPLUS_LABELS classes (contempt
    included). A model without a contempt column raises ValueError."""
    rows = np.asarray(rows)
    fp = data.ferplus_label[rows].astype(np.int64)
    keep = fp >= 0
    return classification_metrics(fp[keep], to_label_set(np.asarray(probs)[keep], model_labels, FERPLUS_LABELS),
                                  FERPLUS_LABELS)


# ---------------------------------------------------------------- face detection on WIDER FACE

WIDTH_BINS = (0, 16, 32, 64, 128, float("inf"))
WIDTH_LABELS = ("<16", "16-32", "32-64", "64-128", "128+")


def iou_matrix(a_xyxy, b_xyxy) -> np.ndarray:
    a = np.asarray(a_xyxy, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b_xyxy, dtype=np.float64).reshape(-1, 4)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_faces(pred_xyxy, scores, gt_xyxy, gt_invalid, iou_threshold: float = 0.5) -> tuple[np.ndarray, int]:
    """(hit per ground-truth face, false positives). Greedy in descending score. A prediction that
    matches no unmatched valid face but overlaps an invalid one is ignored. Invalid faces are never
    hits; callers drop them."""
    gt_invalid = np.asarray(gt_invalid, dtype=bool)
    hit = np.zeros(len(gt_invalid), dtype=bool)
    pred = np.asarray(pred_xyxy, dtype=np.float64).reshape(-1, 4)
    if len(pred) == 0:
        return hit, 0
    iou = iou_matrix(pred, gt_xyxy)
    fp = 0
    for p in np.argsort(-np.asarray(scores), kind="stable"):
        free = np.where(~gt_invalid & ~hit, iou[p], -1.0)
        if free.max(initial=-1.0) >= iou_threshold:
            hit[int(free.argmax())] = True
        elif np.where(gt_invalid, iou[p], -1.0).max(initial=-1.0) >= iou_threshold:
            continue
        else:
            fp += 1
    return hit, fp


def recall_by_width(widths_px, hits) -> dict[str, dict]:
    w = np.asarray(widths_px, dtype=np.float64)
    h = np.asarray(hits, dtype=bool)
    out = {}
    for label, lo, hi in zip(WIDTH_LABELS, WIDTH_BINS[:-1], WIDTH_BINS[1:]):
        m = (w >= lo) & (w < hi)
        n = int(m.sum())
        out[label] = {"n": n, "recall": float(h[m].mean()) if n else None}
    return out


ATTRIBUTE_GROUPS = ("all", "clean", "pose_atypical", "occlusion_partial", "occlusion_heavy", "illumination_extreme",
                    "blur_heavy", "expression_exaggerated")


def recall_by_attribute(attrs, hits, widths_px, min_px: float) -> dict[str, dict]:
    """Recall over the faces at least min_px wide in the pixels the detector read: all of them, the clean ones (sharp
    or normal blur, normal light, no occlusion, a typical pose) and each hard WIDER attribute. attrs: (k,6) in
    vision_data.WIDER_ATTRS order."""
    a = np.asarray(attrs, dtype=np.float64).reshape(-1, 6)
    h = np.asarray(hits, dtype=bool)
    keep = np.asarray(widths_px, dtype=np.float64) >= min_px
    blur, expression, light, _, occlusion, pose = a.T
    masks = {"all": keep, "clean": keep & (blur <= 1) & (light == 0) & (occlusion == 0) & (pose == 0),
             "pose_atypical": keep & (pose == 1), "occlusion_partial": keep & (occlusion == 1),
             "occlusion_heavy": keep & (occlusion == 2), "illumination_extreme": keep & (light == 1),
             "blur_heavy": keep & (blur == 2), "expression_exaggerated": keep & (expression == 1)}
    return {k: {"n": int(m.sum()), "recall": float(h[m].mean()) if m.any() else None} for k, m in masks.items()}


def evaluate_detector(detector, images_dir, gt, limit: int | None = None, min_px: float | None = None) -> dict:
    """Recall by face width (in the pixels the detector read) and false positives per image over `gt`
    (a WiderImage list; the first `limit` of them if given). Invalid faces are neither hits nor misses. With
    min_px, and attributes on every image, also recall by WIDER attribute over the faces at least min_px wide."""
    images_dir = Path(images_dir)
    use_attrs = min_px is not None and all(item.attrs is not None for item in gt[:limit])
    widths, hits, fps, times, attrs = [], [], 0, [], []
    for item in gt[:limit]:
        img = cv2.imread(str(images_dir / item.path))
        if img is None:
            raise FileNotFoundError(images_dir / item.path)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        faces = detector.detect(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        pred = np.array([[f.box[0], f.box[1], f.box[0] + f.box[2], f.box[1] + f.box[3]] for f in faces],
                        dtype=np.float64).reshape(-1, 4)
        scores = np.array([f.score for f in faces], dtype=np.float64)
        b = item.boxes
        gt_xyxy = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]) if len(b) else np.zeros((0, 4))
        hit, fp = match_faces(pred, scores, gt_xyxy, item.invalid)
        valid = ~item.invalid
        widths.append(b[valid, 2] * detector.input_scale(h, w))
        hits.append(hit[valid])
        if use_attrs:
            attrs.append(item.attrs[valid])
        fps += fp
    all_w = np.concatenate(widths) if widths else np.zeros(0)
    all_h = np.concatenate(hits) if hits else np.zeros(0, dtype=bool)
    out = {
        "images": len(times),
        "faces": int(len(all_w)),
        "bins": recall_by_width(all_w, all_h),
        "fp_per_image": fps / len(times) if times else 0.0,
        "ms_p50": float(np.percentile(times, 50)) if times else 0.0,
    }
    if use_attrs:
        out["attributes"] = recall_by_attribute(np.concatenate(attrs) if attrs else np.zeros((0, 6)), all_h, all_w, min_px)
        out["attributes_min_px"] = min_px
    return out


# ---------------------------------------------------------------- face widths IRO sees

def face_width_px(distance_m: float, hfov_deg: float, image_w_px: float, face_w_m: float = 0.15) -> float:
    return image_w_px / (2 * math.tan(math.radians(hfov_deg) / 2)) * face_w_m / distance_m


def face_width_table(distances=(0.5, 1.0, 2.0), hfovs=(70, 110), widths=(640, 320)) -> list[dict]:
    return [{"distance_m": d, "hfov_deg": f, "image_w_px": w, "face_w_px": face_width_px(d, f, w)}
            for f in hfovs for w in widths for d in distances]


def person_recall(detect_fn, image_paths) -> dict:
    """Images with at least one person box. detect_fn(path) returns an object whose .detections have a .label."""
    paths = list(image_paths)
    found = sum(any(d.label == "person" for d in detect_fn(p).detections) for p in paths)
    return {"n": len(paths), "found": found, "recall": found / len(paths) if paths else 0.0}
