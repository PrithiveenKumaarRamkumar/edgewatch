"""Leakage check for C2 (vicksam FER-Plus): FER+ 8-class accuracy per FER2013 split, against C4 (Microsoft's
FER+ VGG13, trained on FER+ Train only) as the reference. Same scoring path as the benchmark's accuracy phase."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from edgewatch.bench.vision_data import load_fer  # noqa: E402
from edgewatch.bench.vision_metrics import score_ferplus8  # noqa: E402
from edgewatch.emotion.onnx_classifier import classifier_for  # noqa: E402

data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
rng = np.random.default_rng(0)
train = np.sort(rng.choice(data.rows("Training"), size=len(data.rows("PrivateTest")), replace=False))
splits = {"Training (random 3,589)": train, "PublicTest": data.rows("PublicTest"), "PrivateTest": data.rows("PrivateTest")}
for key in sys.argv[2:]:
    model = classifier_for(key, repo / "models" / "emotion", 4)
    for name, rows in splits.items():
        t0 = time.perf_counter()
        probs = np.concatenate([model.predict([cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in data.pixels[rows[i:i + 64]]])
                                for i in range(0, len(rows), 64)])
        m = score_ferplus8(probs, model.labels, data, rows)
        acc = m.get("accuracy")
        n = int((data.ferplus_label[rows] >= 0).sum())
        print(f"{key:14s} {name:24s} FER+ 8-class accuracy {acc:.4f} macro-F1 {m.get('macro_f1', float('nan')):.3f} "
              f"on {n} rows ({time.perf_counter() - t0:.0f} s)", flush=True)
