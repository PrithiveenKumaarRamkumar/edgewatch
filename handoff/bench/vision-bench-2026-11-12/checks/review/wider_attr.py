"""Recall by WIDER attribute for faces >= min_w detector px (IRO-relevant sizes). argv: repo min_w iou pkl:thr ..."""
import pickle
import sys
from pathlib import Path

import numpy as np

repo, min_w, iou_t = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import WIDER_GT_MEMBER  # noqa: E402
from edgewatch.bench.vision_metrics import match_faces  # noqa: E402

lines = (Path(repo) / "data/vision_bench/wider" / WIDER_GT_MEMBER).read_text().splitlines()
attrs, i = {}, 0
while i < len(lines):
    if not lines[i].strip():
        i += 1; continue
    name, count = lines[i].strip(), int(lines[i + 1]); i += 2
    rows = lines[i:i + max(count, 1)]; i += max(count, 1)
    attrs[name] = np.array([[float(x) for x in r.split()] for r in rows[:count]], np.float64).reshape(-1, 10)
for spec in sys.argv[4:]:
    pkl, thr = spec.rsplit(":", 1); thr = float(thr)
    res = pickle.load(open(pkl, "rb"))
    A, Hh, Ww = [], [], []
    for path, h, w, scale, boxes, scores in res:
        a = attrs[path]; keep = scores >= thr; b, s = boxes[keep], scores[keep]
        pred = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]) if len(b) else np.zeros((0, 4))
        g = a[:, :4]; gt = np.column_stack([g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]]) if len(g) else np.zeros((0, 4))
        inv = a[:, 7] > 0
        hit, _ = match_faces(pred, s, gt, inv, iou_t)
        v = ~inv
        A.append(a[v]); Hh.append(hit[v]); Ww.append(a[v, 2] * scale)
    A, Hh, Ww = np.concatenate(A), np.concatenate(Hh), np.concatenate(Ww)
    big = Ww >= min_w
    groups = {"all": big, "clean": big & (A[:, 4] <= 1) & (A[:, 6] == 0) & (A[:, 8] == 0) & (A[:, 9] == 0),
              "pose atypical": big & (A[:, 9] == 1), "occl partial": big & (A[:, 8] == 1), "occl heavy": big & (A[:, 8] == 2),
              "illum extreme": big & (A[:, 6] == 1), "blur heavy": big & (A[:, 4] == 2), "expr exaggerated": big & (A[:, 5] == 1)}
    print(f"{Path(pkl).name} @ {thr}, faces >= {min_w:g} px, IoU {iou_t}: " +
          "; ".join(f"{k} {Hh[m].mean():.1%} ({int(m.sum())})" for k, m in groups.items() if m.any()))
