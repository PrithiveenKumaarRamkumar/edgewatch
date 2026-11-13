"""Generate the tetrahedron view of the IRO vision benchmark (Excalidraw) from the run's own results.

Three plots, one per task: emotion recognition, face detection and the person check. Each has three axes in an
isometric view: latency (ms) down-right, memory (MB) up-right and accuracy (%) up. Each model is a translucent
tetrahedron from the shared origin to its three values. The gray one is the average of the plot's models, not a
model. Below the plots, every model file has a small plot of its own against that average, on the same scales.

    python handoff/tools/make_vision_bench_tetrahedra.py handoff/vision-bench-tetrahedra-2026-11-13.excalidraw

The values, all measured on the second laptop:
- latency: the mean of a run's timed calls (at least 200), at 1 thread, from vision_results.json;
- memory: that run's process peak RSS, which includes Python and the runtime;
- accuracy:
  - emotion: accuracy on the 2,114 PrivateTest faces where FER2013's label and FER+'s majority agree
    (docs/VISION_BENCH.md, checks/agree_rows.py). It is not in vision_results.json, so it is copied here;
  - face detection: WIDER FACE recall on faces 32-64 px wide in IRO's 640x480 frame;
  - person check: the share of the 49 demo frames in which a person was found.
- C5 int8 is the rebuilt copy, from c5-int8-stem-float/, timed in its own rerun.

Colours follow the dataviz reference palette's categorical slots, in model order. Overlapping series past three
cannot all be told apart by colour, so the small plots and the legends' values carry the identification.
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "handoff" / "bench" / "vision-bench-2026-11-12"

random.seed(13)
EL = []

# ------------------------------------------------------------------ palette (dataviz reference instance, light mode)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
AXIS_INK = "#0b0b0b"
PANEL_BG, PANEL_LINE = "#ffffff", "#e1e0d9"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
AVG = "#7d7c76"                                  # the average reference: a neutral, not a categorical slot
DATUM = "#d32f2f"
FONT = {"sans": 2, "mono": 3}
CW = {"sans": 0.55, "mono": 0.6}                 # average advance per character, in em


# ------------------------------------------------------------------ element helpers
def _base(kind, x, y, w, h, stroke=INK, bg="transparent", sw=1, style="solid", opacity=100):
    e = {"id": f"t{len(EL)}", "type": kind, "x": round(x, 2), "y": round(y, 2), "width": round(w, 2),
         "height": round(h, 2), "angle": 0, "strokeColor": stroke, "backgroundColor": bg, "fillStyle": "solid",
         "strokeWidth": sw, "strokeStyle": style, "roughness": 0, "opacity": opacity, "groupIds": [], "frameId": None,
         "roundness": None, "seed": random.randint(1, 2**31 - 1), "version": 1,
         "versionNonce": random.randint(1, 2**31 - 1), "isDeleted": False, "boundElements": None, "updated": 1,
         "link": None, "locked": False}
    EL.append(e)
    return e


def tw(s, size, font="sans"):
    return max(len(line) for line in s.split("\n")) * size * CW[font]


def text(x, y, s, size=14, font="sans", color=INK, align="left"):
    """align='right' puts the text's right edge at x; 'center' centres it on x."""
    w, h = tw(s, size, font), len(s.split("\n")) * size * 1.25
    left = x - w if align == "right" else x - w / 2 if align == "center" else x
    e = _base("text", left, y, w, h, stroke=color)
    e.update({"text": s, "fontSize": size, "fontFamily": FONT[font], "textAlign": align, "verticalAlign": "top",
              "containerId": None, "originalText": s, "lineHeight": 1.25, "autoResize": True})
    return e


def _points(kind, pts, **kw):
    x0, y0 = pts[0]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    e = _base(kind, x0, y0, max(xs) - min(xs), max(ys) - min(ys), **kw)
    e.update({"points": [[round(px - x0, 2), round(py - y0, 2)] for px, py in pts], "lastCommittedPoint": None,
              "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": None})
    return e


def line(pts, color=INK, sw=1, style="solid", opacity=100):
    return _points("line", pts, stroke=color, sw=sw, style=style, opacity=opacity)


def polygon(pts, fill, opacity):
    """A closed, filled, strokeless shape: its translucency comes from the element's opacity."""
    e = _points("line", [*pts, pts[0]], stroke="transparent", bg=fill, opacity=opacity)
    e["polygon"] = True
    return e


def arrow(p0, p1, color=AXIS_INK, sw=1.5):
    e = _points("arrow", [p0, p1], stroke=color, sw=sw)
    e.update({"endArrowhead": "triangle", "elbowed": False})
    return e


def dot(cx, cy, color, r=4, ring="#ffffff"):
    """A filled marker with a surface ring, so it stays legible where it overlaps."""
    return _base("ellipse", cx - r, cy - r, 2 * r, 2 * r, stroke=ring, bg=color, sw=1.5)


def rect(x, y, w, h, bg, stroke="transparent", sw=1, rounded=False):
    e = _base("rectangle", x, y, w, h, stroke=stroke, bg=bg, sw=sw)
    e["roundness"] = {"type": 3} if rounded else None
    return e


# ------------------------------------------------------------------ data
def load(path):
    return json.load(open(path, encoding="utf-8"))


R = load(BENCH / "vision_results.json")
C5 = load(BENCH / "c5-int8-stem-float" / "vision_results.json")
PAIR = load(BENCH / "wider-0.7-pair" / "vision_results.json")

# Accuracy where FER2013's label and FER+'s majority agree (2,114 PrivateTest faces): docs/VISION_BENCH.md,
# checks/agree_rows.py. The rebuilt C5 int8 copy's 80.4% comes from the same method on
# c5-int8-stem-float/accuracy_probs.npz (2026-11-13); the main run's broken copy scored 10.9%.
AGREE = {"deepface": 69.5, "ferplus": 92.1, "mini_xception": 82.7, "mini_xception_int8": 82.7, "ferplus_vgg13": 87.0,
         "ferplus_vgg13_int8": 86.9, "mobilenetv3_small": 84.0, "mobilenetv3_small_int8": 80.4,
         "efficientnet_lite0": 82.4, "efficientnet_lite0_int8": 82.1, "mobilefacenet": 66.9,
         "mobilefacenet_int8": 67.1, "hsemotion_b0": 69.2}


def speed_run(results, group, key, threads=1, side="any"):
    runs = results["speed"][group][key]["runs"]
    return next(r for r in runs if r.get("threads") in (threads, None) and (side == "any" or r.get("max_side") == side))


def wider_run(results, name, side):
    return next(r for r in results["detectors"]["runs"] if r["detector"] == name and r.get("max_side") == side)


def entry(id_, label, run, accuracy, note=None, int8=False, parent=None):
    lat = run["latency"]["mean_ms"]
    return {"id": id_, "label": label, "ms": lat, "mb": run["rss_peak_mb"], "acc": accuracy, "note": note,
            "int8": int8, "parent": parent or id_}


# emotion: one crop from the faces clip, batch 1, 1 thread
EMO_MODELS = [("deepface", "C1", "deepface"), ("ferplus", "C2", "FER-Plus"), ("mini_xception", "C3", "Mini-Xception"),
              ("ferplus_vgg13", "C4", "FER+ VGG13"), ("mobilenetv3_small", "C5", "MobileNetV3-Small"),
              ("efficientnet_lite0", "C6", "EfficientNet-Lite0"), ("mobilefacenet", "C7", "MobileFaceNet"),
              ("hsemotion_b0", "C8", "HSEmotion B0")]
EMO = [entry(i, lab, speed_run(R, "classifiers", k), AGREE[k]) for k, i, lab in EMO_MODELS]
EMO_FILES = []
for k, i, lab in EMO_MODELS:
    EMO_FILES.append(entry(i, lab, speed_run(R, "classifiers", k), AGREE[k]))
    if k + "_int8" in R["speed"]["classifiers"]:
        if k == "mobilenetv3_small":   # the rebuilt copy: its own rerun, where C5 float took 2.02 ms
            fp = speed_run(C5, "classifiers", k)["latency"]["mean_ms"]
            run = speed_run(C5, "classifiers", k + "_int8")
            note = f"rebuilt copy, own rerun (float {fp:.1f} ms there)"
        else:
            run, note = speed_run(R, "classifiers", k + "_int8"), None
        EMO_FILES.append(entry(i, lab + " int8", run, AGREE[k + "_int8"], note=note, int8=True))

# face detection: IRO's 320-px detection at 1 thread (UltraFace and YOLOv8n-face at their native input, MediaPipe on
# its own threads). Recall on faces 32-64 px wide in IRO's frame: the 16-32 px bin for a 320-px input (scale 0.5),
# the 32-64 px bin for YOLOv8n-face's native 640 (scale 1.0).
def face(id_, label, key, wider_results, wider_name, side, bin_, int8=False):
    acc = 100 * wider_run(wider_results, wider_name, side)["bins"][bin_]["recall"]
    return entry(id_, label, speed_run(R, "detectors", key, side=side), acc, int8=int8)


FACE = [face("D1", "YuNet @0.7", "yunet", PAIR, "yunet@0.7", 320, "16-32"),
        face("D2", "MediaPipe @0.5", "mediapipe", R, "mediapipe", 320, "16-32"),
        face("D3", "UltraFace @0.7", "ultraface", R, "ultraface", None, "16-32"),
        face("D4", "RetinaFace @0.7", "retinaface", PAIR, "retinaface@0.7", 320, "16-32"),
        face("D5", "YOLOv8n-face @0.5", "yoloface", R, "yoloface", None, "32-64")]
FACE_FILES = [FACE[0], face("D1", "YuNet int8 @0.5", "yunet_int8", R, "yunet_int8@0.5", 320, "16-32", int8=True),
              *FACE[1:]]
FACE_FILES[1]["parent"] = "D1"

# person check: IRO's 640x480 speed frame, 1 thread; the 49 demo frames, every one with a person
PERSON_MODELS = [("yolov8n_hailo_640", "P1", "YOLOv8n 640, edgewatch's file"),
                 ("yolov8n_640", "P1", "YOLOv8n 640, exported here"), ("yolov8n_320", "P1", "YOLOv8n 320, exported here")]
PERSON = [entry(i, lab, speed_run(R, "person", k), 100 * R["person"]["models"][k]["recall"])
          for k, i, lab in PERSON_MODELS]
for n, p in enumerate(PERSON):         # one model, three files: each takes its own slot
    p["parent"] = f"P1.{n}"


def average(models):
    return {k: sum(m[k] for m in models) / len(models) for k in ("ms", "mb", "acc")}


GROUPS = [
    {"title": "Emotion Recognition", "models": EMO, "files": EMO_FILES, "ids": "C1–C8", "show_id": True,
     "axes": {"ms": (40, 10), "mb": (200, 50), "acc": (100, 25)},
     "accuracy": "Accuracy: the 2,114 FER2013 PrivateTest faces whose FER2013 and FER+ labels agree.",
     "latency": "One face crop, 1 thread."},
    {"title": "Face Detection", "models": FACE, "files": FACE_FILES, "ids": "D1–D5", "show_id": True,
     "axes": {"ms": (200, 50), "mb": (200, 50), "acc": (100, 25)},
     "accuracy": "Accuracy: WIDER FACE recall on faces 32–64 px wide in IRO's 640×480 frame (about 1–2 m with a "
                 "70° lens). Recall only; false positives are in docs/VISION_BENCH.md.",
     "latency": "IRO's frame at 320 px, 1 thread; UltraFace and YOLOv8n-face at their native input, MediaPipe on "
                "its own threads."},
    {"title": "Person Check", "models": PERSON, "files": PERSON, "ids": "the three", "show_id": False,
     "axes": {"ms": (250, 50), "mb": (200, 50), "acc": (100, 25)},
     "accuracy": "Accuracy: the share of the 49 demo frames in which a person was found (every frame has one).",
     "latency": "IRO's 640×480 frame, 1 thread."},
]
for g in GROUPS:
    g["avg"] = average(g["models"])
    slot = {m["parent"]: SLOTS[n] for n, m in enumerate(g["models"])}
    for m in [*g["models"], *g["files"]]:
        m["colour"] = slot[m["parent"]]
    for axis, (top, _) in g["axes"].items():
        assert all(m[axis] <= top for m in g["files"]), (g["title"], axis)     # every vertex on its axis

# ------------------------------------------------------------------ the isometric projection
COS30, SIN30 = math.cos(math.radians(30)), 0.5
DIRS = {"ms": (COS30, SIN30), "mb": (COS30, -SIN30), "acc": (0.0, -1.0)}   # down-right, up-right, up


def at(o, axis, d):
    return (o[0] + DIRS[axis][0] * d, o[1] + DIRS[axis][1] * d)


def vertices(o, length, axes, v):
    return {a: at(o, a, length * v[a] / axes[a][0]) for a in ("ms", "mb", "acc")}


def tetrahedron(o, length, axes, v, colour, fill=10, front=10, sw=1.5, r=4, dashed_outline=False, hidden=True):
    """Shade, then edges, then vertex markers. The edge from the accuracy vertex to the latency vertex is the hidden
    one, as in the reference sketch, so it is dashed; `hidden` False leaves it out."""
    p = vertices(o, length, axes, v)
    L, M, A = p["ms"], p["mb"], p["acc"]
    polygon([o, L, M, A], colour, fill)              # the silhouette, lightly shaded
    polygon([L, M, A], colour, front)               # the outer face, a little deeper
    line([L, M, A], colour, sw, "dashed" if dashed_outline else "solid")
    if hidden:
        line([A, L], colour, 1, "dashed", opacity=70)
    for q in (L, M, A):
        dot(*q, colour, r)
    return p


def axes_frame(o, length, axes, small=False):
    over = 14 if small else 30
    for a in ("ms", "mb", "acc"):
        arrow(o, at(o, a, length + over), sw=1 if small else 1.5)
    if small:                                       # the axis maxima only
        top = {"acc": f"{axes['acc'][0]:g}%", "mb": f"{axes['mb'][0]:g} MB", "ms": f"{axes['ms'][0]:g} ms"}
        e = at(o, "acc", length + over)
        text(e[0], e[1] - 18, top["acc"], 11, color=MUTED, align="center")
        e = at(o, "mb", length + over)
        text(e[0] + 6, e[1] - 8, top["mb"], 11, color=MUTED)
        e = at(o, "ms", length + over)
        text(e[0] + 6, e[1] - 4, top["ms"], 11, color=MUTED)
        return
    names = {"acc": "Accuracy (%)", "mb": "Memory (MB)", "ms": "Latency (ms)"}
    e = at(o, "acc", length + over)
    text(e[0], e[1] - 30, names["acc"], 16, align="center")
    e = at(o, "mb", length + over)
    text(e[0] + 10, e[1] - 12, names["mb"], 16)
    e = at(o, "ms", length + over)
    text(e[0] + 10, e[1] - 6, names["ms"], 16)
    for a in ("ms", "mb", "acc"):
        top, step = axes[a]
        dx, dy = DIRS[a]
        nx, ny = (-dy, dx) if a != "acc" else (1.0, 0.0)            # perpendicular to the axis
        if a == "ms":
            nx, ny = -nx, -ny                                       # the latency ticks' labels sit below the axis
        v = step
        while v <= top + 1e-9:
            c = at(o, a, length * v / top)
            line([(c[0] - 4 * nx, c[1] - 4 * ny), (c[0] + 4 * nx, c[1] + 4 * ny)], AXIS_INK, 1)
            if a == "acc":
                text(c[0] - 9, c[1] - 7, f"{v:g}", 11, color=MUTED, align="right")
            elif a == "mb":
                text(c[0] + 5, c[1] + 4, f"{v:g}", 11, color=MUTED)
            else:
                text(c[0] - 4, c[1] + 6, f"{v:g}", 11, color=MUTED, align="right")
            v += step


def datum(o, label=True, r=5):
    dot(*o, DATUM, r)
    if label:
        tx, ty = o[0] - 150, o[1] + 34
        text(tx, ty, "Datum (0, 0, 0)", 15, color=DATUM)
        e = arrow((tx + 110, ty), (o[0] - 6, o[1] + 5), color=DATUM, sw=1.2)
        e["endArrowhead"] = "arrow"


def fmt(v, unit):
    if unit == "%":
        return f"{v:.1f}%"
    return f"{v:.1f} {unit}" if v < 100 else f"{v:.0f} {unit}"


# ------------------------------------------------------------------ layout
W = 2010
PLOT_LEN, MINI_LEN = 330, 130
text(40, 30, "Edge AI Performance Comparison", 34)
text(40, 80, "IRO's vision benchmark: every model's latency, memory and accuracy as one tetrahedron from a shared "
             "origin. Measured on the laptop (Surface Laptop 3, i7-1065G7, on AC), 2026-11-12 and 13; IRO's Pi 5 run "
             "replaces these numbers.", 15, color=INK2)
text(40, 102, "Latency is the mean of each run's timed calls (at least 200); memory is the model process's peak RSS, "
              "including Python and the runtime. The gray tetrahedron in each plot is the average of that plot's "
              "models: it is not a model.", 15, color=INK2)
text(40, 128, "Lower latency and memory are better; higher accuracy is better.", 14, color=MUTED)

PX, PY, PW, PH = 40, 176, 630, 1010
for n, g in enumerate(GROUPS):
    x = PX + n * (PW + 20)
    rect(x, PY, PW, PH, PANEL_BG, stroke=PANEL_LINE, rounded=True)
    text(x + 24, PY + 20, g["title"], 24)
    sub = g["accuracy"] + " " + g["latency"]
    words, lines_, cur = sub.split(), [], ""
    for wd in words:                                # wrap at the panel's width
        if tw(cur + " " + wd, 13) > PW - 48 and cur:
            lines_.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    lines_.append(cur)
    text(x + 24, PY + 56, "\n".join(lines_), 13, color=INK2)
    o = (x + 170, PY + 580)
    for m in g["models"]:
        tetrahedron(o, PLOT_LEN, g["axes"], m, m["colour"], fill=6, front=9, hidden=False)
    avg = tetrahedron(o, PLOT_LEN, g["axes"], g["avg"], AVG, fill=10, front=10)
    axes_frame(o, PLOT_LEN, g["axes"])
    datum(o)
    # the average's pointer, as in the reference sketch: into its outer face
    cx = (avg["ms"][0] + avg["mb"][0] + avg["acc"][0]) / 3
    cy = (avg["ms"][1] + avg["mb"][1] + avg["acc"][1]) / 3
    lx, ly = o[0] - 160, o[1] - 236                  # between the 50 and 75 tick labels, clear of both
    text(lx, ly, "Average (gray)", 15, color=INK2)
    text(lx, ly + 20, f"of {g['ids']}, not a model", 12, color=MUTED)
    e = arrow((lx + tw("Average (gray)", 15) + 4, ly + 10), (cx, cy), color=INK2, sw=1)
    e["endArrowhead"] = "arrow"
    # legend, with the values: identification and the exact numbers
    ly0 = PY + 800
    cols = [x + 330, x + 435, x + 540]
    text(x + 24, ly0, "Model", 12, color=MUTED)
    for cx_, head in zip(cols, ("Latency", "Memory", "Accuracy")):
        text(cx_ + 70, ly0, head, 12, color=MUTED, align="right")
    rows = [(m["colour"], f"{m['id']} {m['label']}" if g["show_id"] else m["label"], m) for m in g["models"]]
    rows.append((AVG, f"Average of {g['ids']} (not a model)", g["avg"]))
    for i, (c, lab, v) in enumerate(rows):
        yy = ly0 + 20 + i * 19
        rect(x + 24, yy + 3, 11, 11, c)
        text(x + 42, yy, lab, 13, color=INK if c != AVG else INK2)
        for cx_, (k, u) in zip(cols, (("ms", "ms"), ("mb", "MB"), ("acc", "%"))):
            text(cx_ + 70, yy, fmt(v[k], u), 12, font="mono", align="right")

# small multiples: every model file against its group's average, on the same scales
SY = PY + PH + 50
text(40, SY, "Each model file against its group's average", 26)
text(40, SY + 40, "Same scales as the plot above it. Gray: that group's average, the same in every small plot. "
                  "Dashed outline: an int8 copy of the model in the same colour.", 15, color=INK2)
y = SY + 84
CELL_W, CELL_H = 282, 318
for g in GROUPS:
    text(40, y, g["title"], 20)
    y += 34
    for i, m in enumerate(g["files"]):
        col, row = i % 7, i // 7
        cx, cy = 40 + col * CELL_W, y + row * CELL_H
        rect(cx, cy, CELL_W - 14, CELL_H - 16, PANEL_BG, stroke=PANEL_LINE, rounded=True)
        o = (cx + 58, cy + 170)
        tetrahedron(o, MINI_LEN, g["axes"], g["avg"], AVG, fill=16, front=12, sw=1, r=3)
        tetrahedron(o, MINI_LEN, g["axes"], m, m["colour"], fill=18, front=14, sw=1.5, r=3,
                    dashed_outline=m["int8"])
        axes_frame(o, MINI_LEN, g["axes"], small=True)
        datum(o, label=False, r=3.5)
        name = f"{m['id']} {m['label']}" if g["show_id"] else m["label"]
        text(cx + 16, cy + 254, name, 14)
        text(cx + 16, cy + 274, f"{fmt(m['ms'], 'ms')} · {fmt(m['mb'], 'MB')} · {fmt(m['acc'], '%')}", 12,
             font="mono", color=INK2)
        if m.get("note"):
            text(cx + 16, cy + 290, m["note"], 11, color=MUTED)
    y += math.ceil(len(g["files"]) / 7) * CELL_H + 20

text(40, y + 4, "Sources (handoff/bench/vision-bench-2026-11-12/): vision_results.json for latency, memory, WIDER "
                "recall and the demo frames; wider-0.7-pair/ for YuNet and RetinaFace at 0.7; c5-int8-stem-float/ for "
                "the rebuilt C5 int8 copy, timed in a short rerun whose clock ran faster than the main run's.", 13,
         color=MUTED)
text(40, y + 22, "Emotion accuracy where both answer keys agree: docs/VISION_BENCH.md (checks/agree_rows.py). "
                 "Generated by handoff/tools/make_vision_bench_tetrahedra.py.", 13, color=MUTED)

doc = {"type": "excalidraw", "version": 2, "source": "edgewatch handoff/tools/make_vision_bench_tetrahedra.py",
       "elements": EL, "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None}, "files": {}}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "handoff" / "vision-bench-tetrahedra-2026-11-13.excalidraw"
out.write_bytes((json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
print(f"{out}: {len(EL)} elements")
