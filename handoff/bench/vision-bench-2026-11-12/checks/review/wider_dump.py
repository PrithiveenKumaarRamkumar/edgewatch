"""Run one detector over WIDER FACE val at a low score threshold and save every box and score (read-only on the repo).
argv: repo key side threshold out.npz"""
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

repo, key, side, thr, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import WIDER_GT_MEMBER, WIDER_IMAGES_PREFIX, read_wider_gt  # noqa: E402
from edgewatch.bench.vision_speed import detector_ecfg  # noqa: E402
from edgewatch.emotion.faces import make_detector  # noqa: E402

root = Path(repo) / "data/vision_bench/wider"
gt = read_wider_gt(root / WIDER_GT_MEMBER)
side = None if side == "native" else int(side)
ecfg = detector_ecfg(key, side, 4)
ecfg["score_threshold"] = thr
det = make_detector(ecfg, Path(repo) / "models/emotion")
res = []
t0 = time.perf_counter()
for item in gt:
    img = cv2.imread(str(root / WIDER_IMAGES_PREFIX / item.path))
    h, w = img.shape[:2]
    faces = det.detect(img)
    boxes = np.array([f.box for f in faces], np.float64).reshape(-1, 4)
    scores = np.array([f.score for f in faces], np.float64)
    res.append((item.path, h, w, det.input_scale(h, w), boxes, scores))
getattr(det, "close", lambda: None)()
with open(out, "wb") as f:
    pickle.dump(res, f)
print(f"{key} side={side} thr={thr}: {len(res)} images in {time.perf_counter() - t0:.0f} s -> {out}")
