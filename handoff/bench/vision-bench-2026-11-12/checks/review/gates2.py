"""IRO's real gates on the emotion model's (unsmoothed, single-image) top probability: decider 0.5 (non-neutral),
reflex 0.55, bridge 0.6, decider level 2 at 0.65 and level 3 at 0.85. Raw model outputs, as IRO sees them (8-class
models keep their contempt column)."""
import sys
import numpy as np
repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch.bench.vision_data import load_fer
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS

z = np.load(repo + "/handoff/bench/vision-bench-2026-11-12/accuracy_probs.npz")
data = load_fer(repo + "/data/vision_bench/fer2013.npz")
rows = z["rows"]
fer_lab = np.array([EMOTIONS[i] for i in data.fer_label[rows]])
fp = data.ferplus_label[rows].astype(int)
fp_lab = np.array([FERPLUS_LABELS[i] if i >= 0 else "" for i in fp])
kept = fp >= 0
cons = kept & (fp_lab == fer_lab)
models = ["deepface", "ferplus", "mini_xception", "ferplus_vgg13", "mobilenetv3_small", "efficientnet_lite0", "hsemotion_b0"]
NEG = ("angry", "disgust", "fear", "sad")
for thr in (0.5, 0.65, 0.85):
    print(f"\n== top label non-neutral with top p >= {thr}: n passing (of 3589), precision vs FER+ (rows FER+ kept), vs FER2013, vs consensus rows")
    for m in models:
        P = z[m].astype(np.float64); labs = np.array(z[m + ".labels"])
        top = P.max(1); pred = labs[P.argmax(1)]
        g = (pred != "neutral") & (top >= thr)
        pf = (pred[g & kept] == fp_lab[g & kept]).mean()
        p13 = (pred[g] == fer_lab[g]).mean()
        pc = (pred[g & cons] == fer_lab[g & cons]).mean()
        print(f"{m:20s} pass {int(g.sum()):4d} ({g.mean():.1%})  prec FER+ {pf:.3f}  FER2013 {p13:.3f}  consensus {pc:.3f}")
print("\n== negative emotions at the decider gate (top label, p >= 0.5): FER+ labels (rows FER+ kept)")
print("   recall = share of true-<c> faces called <c> with p>=0.5; precision = share of those calls that are true <c>")
for m in models:
    P = z[m].astype(np.float64); labs = np.array(z[m + ".labels"])
    top = P.max(1); pred = labs[P.argmax(1)]
    out = []
    for c in NEG:
        call = (pred == c) & (top >= 0.5) & kept
        true = (fp_lab == c) & kept
        rec = (call & true).sum() / max(true.sum(), 1)
        prec = (call & true).sum() / max(call.sum(), 1)
        out.append(f"{c[:3]} R {rec:.2f} P {prec:.2f} (calls {int(call.sum())}/true {int(true.sum())})")
    print(f"{m:20s} " + " | ".join(out))
print("\n== the same on FER2013 labels (all 3589 rows)")
for m in models:
    P = z[m].astype(np.float64); labs = np.array(z[m + ".labels"])
    top = P.max(1); pred = labs[P.argmax(1)]
    out = []
    for c in NEG:
        call = (pred == c) & (top >= 0.5)
        true = fer_lab == c
        rec = (call & true).sum() / max(true.sum(), 1)
        prec = (call & true).sum() / max(call.sum(), 1)
        out.append(f"{c[:3]} R {rec:.2f} P {prec:.2f} (calls {int(call.sum())}/true {int(true.sum())})")
    print(f"{m:20s} " + " | ".join(out))
print("\n== FER-Plus: how often each class is the top label at all (3589 rows), and the true FER+ / FER2013 counts")
P = z["ferplus"].astype(np.float64); labs = np.array(z["ferplus.labels"]); pred = labs[P.argmax(1)]
for c in FERPLUS_LABELS:
    print(f"  {c:9s} predicted {int((pred==c).sum()):4d} | FER+ true {int((fp_lab==c).sum()):4d} | FER2013 true {int((fer_lab==c).sum()):4d}")
