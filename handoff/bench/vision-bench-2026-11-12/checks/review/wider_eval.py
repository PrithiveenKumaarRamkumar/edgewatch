"""Evaluate dumped detections with the benchmark's own match_faces: finer width bins, FP sizes, clean faces, IoU.
argv: repo pkl thresholds(comma) [iou]"""
import pickle
import sys
from pathlib import Path

import numpy as np

repo, pkl, thrs = sys.argv[1], sys.argv[2], [float(t) for t in sys.argv[3].split(",")]
iou_t = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import WIDER_GT_MEMBER  # noqa: E402
from edgewatch.bench.vision_metrics import match_faces  # noqa: E402

root = Path(repo) / "data/vision_bench/wider"
lines = (root / WIDER_GT_MEMBER).read_text().splitlines()
attrs, i = {}, 0                      # path -> (k,10) rows: x y w h blur expr illum invalid occl pose
while i < len(lines):
    if not lines[i].strip():
        i += 1; continue
    name, count = lines[i].strip(), int(lines[i + 1]); i += 2
    rows = lines[i:i + max(count, 1)]; i += max(count, 1)
    attrs[name] = np.array([[float(x) for x in r.split()] for r in rows[:count]], np.float64).reshape(-1, 10)
res = pickle.load(open(pkl, "rb"))
BINS = [16, 20, 24, 32, 40, 48, 64, 128, 1e9]
print(f"{Path(pkl).name}, IoU >= {iou_t}")
for thr in thrs:
    W, H, CLEAN, FPW = [], [], [], []
    for path, h, w, scale, boxes, scores in res:
        a = attrs[path]
        keep = scores >= thr
        b, s = boxes[keep], scores[keep]
        pred = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]]) if len(b) else np.zeros((0, 4))
        g = a[:, :4]
        gt = np.column_stack([g[:, 0], g[:, 1], g[:, 0] + g[:, 2], g[:, 1] + g[:, 3]]) if len(g) else np.zeros((0, 4))
        inv = a[:, 7] > 0
        hit, _ = match_faces(pred, s, gt, inv, iou_t)
        # FP sizes: redo the greedy pass to know which predictions were FPs
        from edgewatch.bench.vision_metrics import iou_matrix
        if len(pred):
            iou = iou_matrix(pred, gt) if len(gt) else np.zeros((len(pred), 0))
            used = np.zeros(len(gt), bool)
            for p in np.argsort(-s, kind="stable"):
                free = np.where(~inv & ~used, iou[p], -1.0) if len(gt) else np.array([-1.0])
                if free.max(initial=-1.0) >= iou_t:
                    used[int(free.argmax())] = True
                elif len(gt) and np.where(inv, iou[p], -1.0).max(initial=-1.0) >= iou_t:
                    continue
                else:
                    FPW.append(b[p, 2] * scale)
        v = ~inv
        W.append(a[v, 2] * scale); H.append(hit[v])
        clean = (a[:, 4] <= 1) & (a[:, 6] == 0) & (a[:, 8] == 0) & (a[:, 9] == 0)
        CLEAN.append(clean[v])
    W, H, CLEAN, FPW = np.concatenate(W), np.concatenate(H), np.concatenate(CLEAN), np.array(FPW)
    n_img = len(res)
    def row(mask):
        out = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = mask & (W >= lo) & (W < hi)
            out.append(f"{int(lo)}-{'' if hi > 1e8 else int(hi)}: {H[m].mean():.1%} ({int(m.sum())})" if m.any() else f"{lo}: -")
        return "  ".join(out)
    print(f"\n thr {thr}: FP/image {len(FPW) / n_img:.3f}; FP with width >= 20 px: {(FPW >= 20).sum() / n_img:.3f}/image; "
          f">= 32 px: {(FPW >= 32).sum() / n_img:.3f}/image")
    print("  all valid faces : " + row(np.ones_like(H)))
    print("  clean faces     : " + row(CLEAN))
