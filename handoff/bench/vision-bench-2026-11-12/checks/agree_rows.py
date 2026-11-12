"""Accuracy and macro-F1 on the PrivateTest rows where the FER2013 label and the FER+ majority label agree (7 classes,
contempt excluded), from the saved accuracy_probs.npz: the rows both answer keys back."""
import sys
import numpy as np
repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import load_fer
from edgewatch.bench.vision_metrics import classification_metrics, to_label_set
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS
z = np.load(repo + "/handoff/bench/vision-bench-2026-11-12/accuracy_probs.npz")
data = load_fer(repo + "/data/vision_bench/fer2013.npz")
rows = z["rows"]
fer = data.fer_label[rows].astype(int)
fp = data.ferplus_label[rows].astype(int)
fp7 = np.array([EMOTIONS.index(FERPLUS_LABELS[i]) if i >= 0 and FERPLUS_LABELS[i] in EMOTIONS else -1 for i in fp])
agree = (fp7 >= 0) & (fp7 == fer)
print(f"rows where FER2013 and FER+ agree: {int(agree.sum())} of {len(rows)}")
for key in [k for k in z.files if not k.startswith("rows") and not k.endswith(".labels")]:
    labels = [str(s) for s in z[key + ".labels"]] if key + ".labels" in z.files else None
    if labels is None:
        continue
    p7 = to_label_set(z[key][agree], labels, EMOTIONS)
    m = classification_metrics(fer[agree], p7, EMOTIONS)
    print(f"{key:28s} accuracy {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f}")
