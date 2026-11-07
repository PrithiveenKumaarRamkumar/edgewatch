"""Compare edgewatch's emotion path with the deepface package (run where deepface is installed):

  python -m edgewatch emotion check --images <folder of face photos>

1. model     the same face crops through EmotionModel and through DeepFace.analyze(crop,
             detector_backend="skip"): the graph and the preprocessing must agree (expected: equal).
2. pipeline  each photo through DeepFace.analyze(photo, detector_backend=<yunet|opencv>, align=True)
             and through edgewatch's detector + crop + EmotionModel, faces matched by overlap.
             Detection and alignment are implemented separately, so small differences are expected;
             the report gives how often the top emotion agrees.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .classifier import EMOTIONS, EmotionModel
from .faces import face_crop, make_detector, model_path
from .tracking import iou


def _deepface():
    from .. import winrt

    winrt.ensure_msvc_runtime()
    from deepface import DeepFace

    return DeepFace


def compare(images: list[Path], models_dir: Path, detector: str = "yunet") -> dict:
    DeepFace = _deepface()
    import cv2

    model = EmotionModel(model_path(models_dir, "emotion"))
    det = make_detector({"detector": detector}, models_dir)
    df_detector = "opencv" if detector == "haar" else detector
    rows, model_rows = [], []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            continue
        faces = det.detect(img)
        crops = [face_crop(img, f, 0, align=True) for f in faces]
        ours = model.predict(crops) if crops else np.zeros((0, 7))
        # 1. the model and preprocessing alone: identical crops
        for crop, p in zip(crops, ours):
            ref = DeepFace.analyze(crop, actions=["emotion"], detector_backend="skip", enforce_detection=False,
                                   silent=True)[0]["emotion"]
            r = np.array([ref[k] / 100.0 for k in EMOTIONS])
            model_rows.append({"image": path.name, "max_abs_diff": float(np.abs(r - p).max()),
                               "same_top": EMOTIONS[int(np.argmax(r))] == EMOTIONS[int(np.argmax(p))]})
        # 2. the whole path: deepface's own detection, alignment and crop
        try:
            refs = DeepFace.analyze(str(path), actions=["emotion"], detector_backend=df_detector, align=True,
                                    enforce_detection=True, silent=True)
        except ValueError:  # deepface found no face
            refs = []
        for ref in refs:
            reg = ref["region"]
            box = (reg["x"], reg["y"], reg["w"], reg["h"])
            best = max(range(len(faces)), key=lambda i: iou(box, faces[i].box), default=None)
            match = best is not None and iou(box, faces[best].box) >= 0.5
            r = np.array([ref["emotion"][k] / 100.0 for k in EMOTIONS])
            rows.append({"image": path.name, "deepface_top": ref["dominant_emotion"],
                         "edgewatch_top": EMOTIONS[int(np.argmax(ours[best]))] if match else None,
                         "iou": round(iou(box, faces[best].box), 3) if best is not None else None,
                         "max_abs_diff": round(float(np.abs(r - ours[best]).max()), 4) if match else None})
    matched = [r for r in rows if r["edgewatch_top"] is not None]
    return {
        "images": len(images), "detector": detector,
        "model": {"faces": len(model_rows), "same_top": sum(r["same_top"] for r in model_rows),
                  "max_abs_diff": max((r["max_abs_diff"] for r in model_rows), default=None)},
        "pipeline": {"deepface_faces": len(rows), "matched": len(matched),
                     "same_top": sum(r["deepface_top"] == r["edgewatch_top"] for r in matched),
                     "median_abs_diff": float(np.median([r["max_abs_diff"] for r in matched])) if matched else None,
                     "rows": rows},
    }
