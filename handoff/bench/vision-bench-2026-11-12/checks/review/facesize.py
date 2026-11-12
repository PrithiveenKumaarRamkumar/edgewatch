"""Classifier accuracy when the face crop is smaller than FER2013's 48 px (PublicTest only: no PrivateTest)."""
import sys
from pathlib import Path

import cv2
import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import load_fer  # noqa: E402
from edgewatch.bench.vision_metrics import score_fer2013, score_ferplus  # noqa: E402
from edgewatch.emotion.onnx_classifier import classifier_for  # noqa: E402

data = load_fer(Path(repo) / "data/vision_bench/fer2013.npz")
rows = data.rows("PublicTest")
for key in sys.argv[2:]:
    model = classifier_for(key, Path(repo) / "models/emotion", 4)
    out = []
    for s in (48, 40, 34, 28, 24, 20, 17):
        imgs = [cv2.cvtColor(p if s == 48 else cv2.resize(p, (s, s), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
                for p in data.pixels[rows]]
        probs = np.concatenate([model.predict(imgs[i:i + 64]) for i in range(0, len(imgs), 64)])
        a = score_ferplus(probs, model.labels, data, rows)
        b = score_fer2013(probs, model.labels, data, rows)
        out.append(f"{s}px FER+ {a['accuracy']:.3f}/{a['macro_f1']:.3f} FER2013 {b['accuracy']:.3f}")
    print(f"{key:18s} " + " | ".join(out), flush=True)
