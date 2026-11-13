"""The benchmark's per-file tables for IRO's Pi 5 run, in the layout of the laptop's: latency (each run's mean
at 1 thread), memory (the process's peak RSS) and accuracy, with the CPU clock at the start and end of each
timed loop. Every number is read from a results file or computed from one; nothing is typed in.

- Latency, memory and the clock come from the RPi 5 run (pi-2026-11-13/vision_results.json).
- The Pi run did not measure accuracy: its accuracy and detectors phases were not run, since accuracy does not
  depend on the machine for these models. So:
  - emotion accuracy is "both keys agree" (FER2013's label equals FER+'s majority, 2,114 PrivateTest faces),
    computed here from the laptop's accuracy_probs.npz with checks/agree_rows.py's method (the rebuilt C5 int8
    copy from c5-int8-stem-float/);
  - face recall is the laptop's WIDER FACE recall on faces 32-64 px wide in IRO's 640x480 frame: the 16-32 px
    bin at a 320-px input, the 32-64 px bin for YOLOv8n-face at its native 640 (main run; wider-0.7-pair/ for
    YuNet and RetinaFace at 0.7);
  - person found is the Pi's own person phase.

From the repo root, with the edgewatch venv's Python (needs data/vision_bench/fer2013.npz for the emotion column):

    python handoff/bench/vision-bench-2026-11-12/checks/pi_tables.py > handoff/bench/vision-bench-2026-11-12/pi-2026-11-13/tables.md
"""
import json
from pathlib import Path

import numpy as np

from edgewatch.bench.vision_data import load_fer
from edgewatch.bench.vision_metrics import classification_metrics, to_label_set
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS

B = Path("handoff/bench/vision-bench-2026-11-12")
P = json.load(open(B / "pi-2026-11-13/vision_results.json", encoding="utf-8"))
L = json.load(open(B / "vision_results.json", encoding="utf-8"))
PAIR = json.load(open(B / "wider-0.7-pair/vision_results.json", encoding="utf-8"))


def agree_accuracy(npz_path):
    """checks/agree_rows.py's method: accuracy on the PrivateTest rows where FER2013's label and FER+'s majority
    agree (7 classes, contempt excluded)."""
    z = np.load(npz_path)
    data = load_fer("data/vision_bench/fer2013.npz")
    rows = z["rows"]
    fer = data.fer_label[rows].astype(int)
    fp = data.ferplus_label[rows].astype(int)
    fp7 = np.array([EMOTIONS.index(FERPLUS_LABELS[i]) if i >= 0 and FERPLUS_LABELS[i] in EMOTIONS else -1 for i in fp])
    agree = (fp7 >= 0) & (fp7 == fer)
    out = {}
    for key in [k for k in z.files if not k.startswith("rows") and not k.endswith(".labels")]:
        if key + ".labels" in z.files:
            p7 = to_label_set(z[key][agree], [str(s) for s in z[key + ".labels"]], EMOTIONS)
            out[key] = classification_metrics(fer[agree], p7, EMOTIONS)["accuracy"]
    return out, int(agree.sum())


def run(group, key, side="any"):
    for r in P["speed"][group][key]["runs"]:
        if r.get("threads") in (1, None) and (side == "any" or r.get("max_side") == side):
            return r
    raise KeyError((group, key, side))


def clock(r):
    a = (r.get("loop") or {}).get("arm_mhz") or [None, None]
    return f"{a[0]} → {a[1]}"


def recall(results, name, side, bin_):
    r = next(x for x in results["detectors"]["runs"] if x["detector"] == name and x.get("max_side") == side)
    return 100 * r["bins"][bin_]["recall"]


acc, n_agree = agree_accuracy(B / "accuracy_probs.npz")
acc_c5, _ = agree_accuracy(B / "c5-int8-stem-float/accuracy_probs.npz")
acc["mobilenetv3_small_int8"] = acc_c5["mobilenetv3_small_int8"]      # the rebuilt copy, which the Pi ran

EMO = [("deepface", "C1 deepface"), ("ferplus", "C2 FER-Plus"), ("mini_xception", "C3 Mini-Xception"),
       ("mini_xception_int8", "C3 int8"), ("ferplus_vgg13", "C4 FER+ VGG13"), ("ferplus_vgg13_int8", "C4 int8"),
       ("mobilenetv3_small", "C5 MobileNetV3-Small"), ("mobilenetv3_small_int8", "C5 int8 (the rebuilt copy)"),
       ("efficientnet_lite0", "C6 EfficientNet-Lite0"), ("efficientnet_lite0_int8", "C6 int8"),
       ("mobilefacenet", "C7 MobileFaceNet"), ("mobilefacenet_int8", "C7 int8"), ("hsemotion_b0", "C8 HSEmotion B0")]
emo_runs = [(lab, run("classifiers", k), acc[k]) for k, lab in EMO]
ns = [r["latency"]["n"] for _, r, _ in emo_runs]
cond = P["speed"]["conditions"]
print(f"IRO's Raspberry Pi 5 run ({cond['time']}, host {cond['host']}, {cond['pi']['model']}, governor "
      f"{cond['pi']['governor']}), runs/20261113-163331-vision-bench. Latency is the mean of each run's timed calls "
      f"at 1 thread; memory is the process's peak RSS (Linux VmHWM); the clock is the ARM clock at the start and end "
      f"of the timed loop (full speed is 2400 MHz). IRO has no fan and was throttled for most of the run.\n")
print(f"**Emotion.** 1 thread, {min(ns):,} to {max(ns):,} timed calls per run. Accuracy was not measured on the Pi: "
      f"it is the laptop's, where both answer keys agree ({n_agree:,} PrivateTest faces).\n")
print("| File | Latency (ms) | Memory (MB) | Accuracy (laptop) | Clock (MHz) |")
print("|---|---|---|---|---|")
for lab, r, a in emo_runs:
    print(f"| {lab} | {r['latency']['mean_ms']:.2f} | {r['rss_peak_mb']:.1f} | {100 * a:.1f}% | {clock(r)} |")

FACE = [("D1 YuNet @0.7", "yunet", 320, PAIR, "yunet@0.7", 320, "16-32"),
        ("D1 YuNet int8 @0.5", "yunet_int8", 320, L, "yunet_int8@0.5", 320, "16-32"),
        ("D2 MediaPipe @0.5", "mediapipe", 320, L, "mediapipe", 320, "16-32"),
        ("D3 UltraFace @0.7", "ultraface", None, L, "ultraface", None, "16-32"),
        ("D4 RetinaFace @0.7", "retinaface", 320, PAIR, "retinaface@0.7", 320, "16-32"),
        ("D5 YOLOv8n-face @0.5", "yoloface", None, L, "yoloface", None, "32-64")]
face_runs = [(lab, run("detectors", k, side), recall(res, name, ws, b)) for lab, k, side, res, name, ws, b in FACE]
ns = [r["latency"]["n"] for _, r, _ in face_runs]
print(f"\n**Face detection.** IRO's frame at 320 px, 1 thread (UltraFace and YOLOv8n-face at their native input, "
      f"MediaPipe on its own threads), {min(ns):,} to {max(ns):,} timed calls per run. Recall was not measured on the "
      f"Pi: it is the laptop's, over the 3,226 WIDER FACE validation images, for faces 32–64 px wide in IRO's frame.\n")
print("| File | Latency (ms) | Memory (MB) | Recall (laptop) | Clock (MHz) |")
print("|---|---|---|---|---|")
for lab, r, rc in face_runs:
    print(f"| {lab} | {r['latency']['mean_ms']:.2f} | {r['rss_peak_mb']:.1f} | {rc:.1f}% | {clock(r)} |")

PERSON = [("yolov8n_hailo_640", "YOLOv8n 640, edgewatch's file"), ("yolov8n_640", "YOLOv8n 640, exported here"),
          ("yolov8n_320", "YOLOv8n 320, exported here")]
pr = [(lab, run("person", k), P["person"]["models"][k]) for k, lab in PERSON]
ns = [r["latency"]["n"] for _, r, _ in pr]
print(f"\n**Person check.** IRO's 640×480 frame, 1 thread, {min(ns):,} to {max(ns):,} timed calls per run. Person found "
      f"is the Pi's own person phase.\n")
print("| File | Latency (ms) | Memory (MB) | Person found (RPi 5) | Clock (MHz) |")
print("|---|---|---|---|---|")
for lab, r, m in pr:
    print(f"| {lab} | {r['latency']['mean_ms']:.2f} | {r['rss_peak_mb']:.1f} | {m['found']} of {m['n']} frames "
          f"({100 * m['recall']:.1f}%) | {clock(r)} |")
