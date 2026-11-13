"""Generate the IRO vision-benchmark drawing (Excalidraw) from the run's own results.

The drawing shows every model the benchmark ran on the second laptop on 2026-11-12: its accuracy, latency, memory and
Pi 5 estimate. It also shows the extra checks behind docs/VISION_BENCH.md and the recommendation for the next branch.

Numbers come from handoff/bench/vision-bench-2026-11-12/vision_results.json and from the two YuNet threshold runs
beside it. The extra checks are not in those files, so they are copied from docs/VISION_BENCH.md, and each block
names its source.

    python handoff/tools/make_vision_bench_drawing.py handoff/vision-bench-2026-11-12.excalidraw

Colours follow the dataviz reference palette:
- one accent (blue) on the recommended choice, the rest grey;
- one blue ramp for the recall grid;
- blue and orange where two series share a chart.
"""
import json
import math
import random
import statistics
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "handoff" / "bench" / "vision-bench-2026-11-12"

random.seed(11)
EL = []

# ------------------------------------------------------------------ palette (dataviz reference instance, light mode)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
PANEL_BG, PANEL_LINE = "#f9f9f7", "#e1e0d9"
ACCENT, SECOND = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 (validated together)
DIM = "#bdbcb4"                                 # de-emphasis grey: every grey bar carries its value label
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"]  # blue 100/200/300/400/500/650
RAMP_EDGES = [0.10, 0.25, 0.50, 0.75, 0.90]    # recall < 10%, < 25%, < 50%, < 75%, < 90%, >= 90%
NOTE_BG = "#fdf3e7"                             # the recommendation panel's wash (orange 50-ish), text stays ink
FONT = {"sans": 2, "mono": 3}
CW = {"sans": 0.55, "mono": 0.6}                # average advance per character, in em


# ------------------------------------------------------------------ element helpers
def _base(kind, x, y, w, h, stroke=INK, bg="transparent", sw=1, style="solid", round_=None, opacity=100):
    e = {"id": f"v{len(EL)}", "type": kind, "x": round(x, 2), "y": round(y, 2), "width": round(w, 2),
         "height": round(h, 2), "angle": 0, "strokeColor": stroke, "backgroundColor": bg, "fillStyle": "solid",
         "strokeWidth": sw, "strokeStyle": style, "roughness": 0, "opacity": opacity, "groupIds": [], "frameId": None,
         "roundness": round_, "seed": random.randint(1, 2**31 - 1), "version": 1,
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


def rect(x, y, w, h, bg, stroke="transparent", sw=1, rounded=False, opacity=100):
    return _base("rectangle", x, y, max(w, 0.5), h, stroke=stroke, bg=bg, sw=sw, round_={"type": 3} if rounded else None,
                 opacity=opacity)


def line(pts, color=AXIS, sw=1, style="solid"):
    x0, y0 = pts[0]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    e = _base("line", x0, y0, max(xs) - min(xs), max(ys) - min(ys), stroke=color, sw=sw, style=style)
    e.update({"points": [[round(px - x0, 2), round(py - y0, 2)] for px, py in pts], "lastCommittedPoint": None,
              "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": None})
    return e


def dot(cx, cy, color, r=5):
    """A filled marker with a 2px surface ring, so it stays legible where it overlaps."""
    return _base("ellipse", cx - r, cy - r, 2 * r, 2 * r, stroke=PANEL_BG, bg=color, sw=2)


def panel(x, y, w, title, sub=None, bg=PANEL_BG):
    """A section's background; close_panel() sets its height once the content is drawn."""
    box = rect(x, y, w, 100, bg=bg, stroke=PANEL_LINE, rounded=True)
    text(x + 24, y + 18, title, 28)
    if sub:
        text(x + 24, y + 58, sub, 15, color=INK2)
    return box, len(EL)


def close_panel(handle, pad=36):
    box, first = handle
    bottom = max(e["y"] + e["height"] for e in EL[first:])
    box["height"] = round(bottom - box["y"] + pad, 2)
    return box["y"] + box["height"]


def wrap(note, width):
    return "\n".join(textwrap.fill(par, width) if len(par) > width else par for par in note.split("\n"))


# ------------------------------------------------------------------ chart helpers
def hbars(x, y, title, items, vmax, ticks, unit="", bar_w=300, label_w=190, fmt=lambda v: f"{v:.1f}", sub=None):
    """Ranked horizontal bars on one baseline. items: (label, value, emphasised, extra_text)."""
    top = y
    if title:
        text(x, y, title, 17)
        top = y + 30
    if sub:
        text(x, top, sub, 12, color=MUTED)
        top += 22
    pitch, bh = 22, 14
    base_x = x + label_w
    bottom = top + pitch * len(items)
    for t in ticks:  # recessive solid gridlines with their tick labels under the plot
        gx = base_x + bar_w * t / vmax
        line([(gx, top - 4), (gx, bottom)], GRID)
        text(gx, bottom + 4, f"{t:g}{unit}", 11, color=MUTED, align="center")
    line([(base_x, top - 4), (base_x, bottom)], AXIS)
    for i, (label, value, emph, extra) in enumerate(items):
        ry = top + i * pitch
        text(base_x - 8, ry, label, 13, color=INK if emph else INK2, align="right")
        if value is None:
            text(base_x + 6, ry, extra or "not measured", 12, color=MUTED)
            continue
        w = bar_w * min(value, vmax) / vmax
        rect(base_x, ry + 1, w, bh, bg=ACCENT if emph else DIM)
        tail = fmt(value) + (f"  {extra}" if extra else "")
        text(base_x + w + 6, ry, tail, 12, color=INK if emph else INK2)
    return bottom + 22


def ramp_colour(v):
    for i, edge in enumerate(RAMP_EDGES):
        if v < edge:
            return RAMP[i], (INK if i < 3 else "#ffffff")
    return RAMP[-1], "#ffffff"


def heatmap(x, y, title, rows, cols, label_w=250, cw=92, ch=26, sub=None):
    """rows: (label, [value or None ...], emphasised). Cells shaded by the one-hue ramp, the value printed inside."""
    text(x, y, title, 17)
    top = y + 30
    if sub:
        text(x, top, sub, 12, color=MUTED)
        top += 22
    for j, c in enumerate(cols):
        text(x + label_w + j * (cw + 2) + cw / 2, top, c, 12, color=INK2, align="center")
    top += 22
    for i, (label, vals, emph) in enumerate(rows):
        ry = top + i * (ch + 2)
        text(x + label_w - 10, ry + 5, label, 13, color=INK if emph else INK2, align="right")
        for j, v in enumerate(vals):
            cx = x + label_w + j * (cw + 2)
            if v is None:
                text(cx + cw / 2, ry + 6, "–", 12, color=MUTED, align="center")
                continue
            bg, fg = ramp_colour(v)
            rect(cx, ry, cw, ch, bg=bg)
            text(cx + cw / 2, ry + 5, f"{100 * v:.1f}%", 13, color=fg, align="center")
    bottom = top + len(rows) * (ch + 2) + 10
    # the scale's legend: one swatch per class, labelled with its range
    labels = ["< 10%", "10–25%", "25–50%", "50–75%", "75–90%", "≥ 90%"]
    lx = x + label_w
    for k, (c, lab) in enumerate(zip(RAMP, labels)):
        rect(lx + k * 86, bottom, 18, 12, bg=c)
        text(lx + k * 86 + 24, bottom - 2, lab, 11, color=MUTED)
    return bottom + 26


def chart_frame(x, y, w, h, xticks, yticks, xmap, ymap, xfmt, yfmt, xlabel, ylabel):
    for t in yticks:
        gy = ymap(t)
        line([(x, gy), (x + w, gy)], GRID)
        text(x - 8, gy - 8, yfmt(t), 11, color=MUTED, align="right")
    for t in xticks:
        gx = xmap(t)
        line([(gx, y), (gx, y + h)], GRID)
        text(gx, y + h + 6, xfmt(t), 11, color=MUTED, align="center")
    line([(x, y + h), (x + w, y + h)], AXIS)
    line([(x, y), (x, y + h)], AXIS)
    text(x + w / 2, y + h + 26, xlabel, 12, color=INK2, align="center")
    text(x, y - 24, ylabel, 12, color=INK2)


def line_chart(x, y, w, h, series, xdom, ydom, xticks, yticks, xlabel, ylabel, xfmt=lambda v: f"{v:g}",
               yfmt=lambda v: f"{v:g}"):
    """series: (name, [(xv, yv)], colour, end_label). 2px lines, >=8px markers, labels in ink."""
    xmap = lambda v: x + w * (v - xdom[0]) / (xdom[1] - xdom[0])
    ymap = lambda v: y + h - h * (v - ydom[0]) / (ydom[1] - ydom[0])
    chart_frame(x, y, w, h, xticks, yticks, xmap, ymap, xfmt, yfmt, xlabel, ylabel)
    for name, pts, colour, end_label in series:
        line([(xmap(a), ymap(b)) for a, b in pts], colour, sw=2)
        for a, b in pts:
            dot(xmap(a), ymap(b), colour, r=4)
        if end_label:
            a, b = pts[-1] if end_label == "end" else pts[0]
            side = 10 if end_label == "end" else -10
            text(xmap(a) + side, ymap(b) - 8, name, 12, color=INK, align="left" if end_label == "end" else "right")
    return xmap, ymap


# ------------------------------------------------------------------ table helper (monospace, padded columns)
def table(x, y, cols, rows, size=13, emph_rows=(), zebra=True, title=None, note=None, note_wrap=150):
    """cols: (header, width, align). rows: list of tuples of str. Returns the y under the table."""
    if title:
        text(x, y, title, 17)
        y += 30

    def fmt_row(cells):
        out = []
        for (head, width, align), cell in zip(cols, cells):
            cell = str(cell)
            out.append(cell.rjust(width) if align == "r" else cell.ljust(width))
        return "  ".join(out).rstrip()

    pitch = size * 1.25 + 5
    total_chars = sum(c[1] for c in cols) + 2 * (len(cols) - 1)
    width = total_chars * size * CW["mono"]
    text(x, y, fmt_row([c[0] for c in cols]), size, "mono", color=INK2)
    line([(x, y + pitch - 2), (x + width, y + pitch - 2)], AXIS)
    y += pitch + 2
    for i, r in enumerate(rows):
        if zebra and i % 2 == 1:
            rect(x - 4, y - 2, width + 8, pitch, bg="#f1f0ec")
        text(x, y, fmt_row(r), size, "mono", color=INK if i in emph_rows else INK2)
        y += pitch
    if note:
        note = wrap(note, note_wrap)
        text(x, y + 6, note, 12, color=MUTED)
        y += 6 + 15 * len(note.split("\n"))
    return y + 12


# ------------------------------------------------------------------ the data
R = json.load(open(BENCH / "vision_results.json", encoding="utf-8"))
T05 = json.load(open(BENCH / "yunet-thresholds" / "at-0.5" / "vision_results.json", encoding="utf-8"))
T67 = json.load(open(BENCH / "yunet-thresholds" / "at-0.6-0.7" / "vision_results.json", encoding="utf-8"))
ACC = R["accuracy"]["models"]
SPC, SPD, SPP = R["speed"]["classifiers"], R["speed"]["detectors"], R["speed"]["person"]
PI = R["report"]["pi"]
FACTOR = PI["factor"]

CLS = [  # key, label, trained on, licence (short forms of the report's training-data and licence tables)
    ("deepface", "C1 deepface", "FER2013", "MIT"),
    ("ferplus", "C2 FER-Plus", "FER+", "none: own robot only"),
    ("mini_xception", "C3 Mini-Xception", "FER2013", "MIT"),
    ("mini_xception_int8", "C3 Mini-Xception int8", "FER2013", "MIT"),
    ("ferplus_vgg13", "C4 FER+ VGG13", "FER+", "MIT"),
    ("ferplus_vgg13_int8", "C4 FER+ VGG13 int8", "FER+", "MIT"),
    ("mobilenetv3_small", "C5 MobileNetV3-Small", "FER2013, tuned here", "BSD-3; ImageNet terms"),
    ("mobilenetv3_small_int8", "C5 MobileNetV3-S int8", "FER2013, tuned here", "BSD-3; ImageNet terms"),
    ("efficientnet_lite0", "C6 EfficientNet-Lite0", "FER2013, tuned here", "Apache-2.0"),
    ("efficientnet_lite0_int8", "C6 EffNet-Lite0 int8", "FER2013, tuned here", "Apache-2.0"),
    ("mobilefacenet", "C7 MobileFaceNet", "RAF-DB, colour", "Apache-2.0; data research-only"),
    ("mobilefacenet_int8", "C7 MobileFaceNet int8", "RAF-DB, colour", "Apache-2.0; data research-only"),
    ("hsemotion_b0", "C8 HSEmotion B0", "AffectNet, colour", "Apache-2.0; data research-only"),
]
CLS_LABEL = {k: lab for k, lab, _, _ in CLS}
FP32 = [k for k, *_ in CLS if not k.endswith("_int8")]
RECOMMENDED_CLS = "ferplus"

# Accuracy where FER2013's label and FER+'s majority agree (2,114 PrivateTest faces): docs/VISION_BENCH.md,
# checks/agree_rows.py. Not in vision_results.json.
AGREE = {"deepface": 69.5, "ferplus": 92.1, "mini_xception": 82.7, "mini_xception_int8": 82.7, "ferplus_vgg13": 87.0,
         "ferplus_vgg13_int8": 86.9, "mobilenetv3_small": 84.0, "mobilenetv3_small_int8": 10.9,
         "efficientnet_lite0": 82.4, "efficientnet_lite0_int8": 82.1, "mobilefacenet": 66.9,
         "mobilefacenet_int8": 67.1, "hsemotion_b0": 69.2}


def run_at(entry, threads, max_side="any"):
    for r in entry["runs"]:
        if r.get("threads") == threads and (max_side == "any" or r.get("max_side") == max_side):
            return r
    return None


def p50(r):
    return r["latency"]["p50_ms"] if r and r.get("latency") else None


def pi_cell(r):
    if not r or not r.get("pi"):
        return "needs Pi run"
    p = r["pi"]
    return f"{p['ms']:.1f} ({p['low']:.1f}–{p['high']:.1f})"


def flag(r):
    loop = (r or {}).get("loop") or {}
    if loop.get("on_ac") is False:
        return "battery"
    if (loop.get("other_cpu_pct") or 0) >= 25:
        return f"load {loop['other_cpu_pct']:.0f}%"
    return ""


def pct(v):
    return f"{100 * v:.1f}"


# ------------------------------------------------------------------ title
W = 3260
text(40, 24, "IRO vision benchmark: every model run, its memory, accuracy and latency, and Pi 5 estimates", 40)
cond = R["speed"]["conditions"]
text(40, 80, "Measured on the second laptop on 2026-11-12. Surface Laptop 3: i7-1065G7, 4 cores / 8 threads, "
     "16.7 GB, Windows 11, on AC, Balanced. One command: python -m edgewatch bench vision. Python 3.14.10, "
     "ONNX Runtime 1.31.1, OpenCV 5.0.0, MediaPipe 1.2.2.", 16, color=INK2)
text(40, 104, "Every number is from handoff/bench/vision-bench-2026-11-12/ unless a block says otherwise. Pi 5 times "
     "are ESTIMATES (section A). Nothing here has run on IRO's Pi yet.", 16, color=INK2)
legend_y = 136
rect(40, legend_y + 2, 18, 12, bg=ACCENT)
text(64, legend_y, "the recommended choice (proposal, waiting for the user's consensus)", 13, color=INK2)
rect(560, legend_y + 2, 18, 12, bg=DIM)
text(584, legend_y, "the other models (context)", 13, color=INK2)

# ------------------------------------------------------------------ A: how to read the Pi 5 estimates
AY = 180
pa = panel(40, AY, W - 80, "A  How the Pi 5 estimates were made, and why 1-thread estimates read low")
text(64, AY + 70, f"× {FACTOR:.2f}", 64, color=INK)
text(64, AY + 156, f"Pi 5 published YOLOv8n 640 (ONNX Runtime fp32): {PI['pi5_ms']:.2f} ms\n"
     f"÷ this laptop, YOLOv8n 640, 4 threads, ORT defaults (spinning on): {PI['anchor_ms']:.2f} ms\n"
     f"   (spinning off, as the person check runs it: {PI['anchor_spin_off_ms']:.2f} ms; shown, not used)\n"
     f"= {FACTOR:.2f}, applied to every fp32 ONNX Runtime p50, with a ±{100 * PI['band']:.0f}% band.\n"
     "int8, OpenCV (YuNet) and MediaPipe rows are not scaled: 'needs Pi run'.", 15, color=INK2)
text(64, AY + 270, "Why the factor is low (plan expected 1.5–4): this 15 W laptop runs multi-core work at\n"
     "full turbo for ~20 s, then drops to its sustained limit. The benchmark timed every row back\n"
     "to back, so every row is the sustained state, which is IRO's state too.\n"
     "So: 4-thread estimates are self-consistent; 2-thread ones read ~1.3× low; 1-thread ones ~2× low\n"
     "(a Pi 5 has no turbo and should scale closer to linearly: an assumption until the Pi run).", 15,
     color=INK)
# the sustained-clock line chart (checks/sustained_4t.py, docs/VISION_BENCH.md section 1)
SUST = [(10, 64.4), (20, 70.8), (30, 127.6), (40, 133.8), (50, 169.1), (60, 164.1), (70, 152.3), (81, 134.4),
        (91, 131.7), (101, 135.3), (111, 131.7)]
cx0 = 1000
text(cx0, AY + 70, "YOLOv8n 640 on 4 threads, run continuously: p50 per 10 s window", 17)
text(cx0, AY + 94, "checks/sustained_4t.py, on AC (not in vision_results.json)", 12, color=MUTED)
xm, ym = line_chart(cx0 + 50, AY + 140, 700, 220, [("YOLOv8n 640, 4 threads", SUST, ACCENT, None)], (0, 120),
                    (0, 200), [0, 20, 40, 60, 80, 100, 120], [0, 50, 100, 150, 200], "seconds into the run",
                    "ms per call (p50)")
text(xm(20) + 6, ym(70.8) + 10, "turbo: 64–71 ms", 12, color=INK)
text(xm(101) - 40, ym(135.3) - 30, "sustained: ~132 ms", 12, color=INK)
# thread scaling: burst vs the benchmark's sustained figures
bx0 = 1900
anchor_rows = []
pr640 = SPP["yolov8n_640"]
for t in (1, 2, 4):
    r = run_at(pr640, t)
    anchor_rows.append((f"{t}", {1: "184.3", 2: "112.3", 4: "71.3"}[t], f"{r['infer_latency']['p50_ms']:.1f}",
                        f"{PI['anchor_ms']:.1f}" if t == 4 else "–", f"{r['infer_latency']['p50_ms'] * FACTOR:.1f}"))
table(bx0, AY + 70, [("threads", 7, "r"), ("burst ms", 9, "r"), ("benchmark ms", 12, "r"), ("anchor ms", 9, "r"),
                     ("Pi 5 est.", 9, "r")], anchor_rows, size=14,
      title="YOLOv8n 640 session.run: short burst vs the benchmark (sustained)",
      note="burst: checks/clock_vs_threads.py (11 s per thread count, a cool start). benchmark: the person phase's\n"
           "session.run p50 (spinning off); anchor: the raw ONNX job, spinning on. Pi 5 est. = benchmark × 1.41.\n"
           "Laptop single-core is 1.8–2.2× a Pi 5 (Geekbench, research note): tiny models follow that, not 1.41.",
      note_wrap=115)
text(bx0, AY + 330, "Read every 'Pi 5 est.' below as the 4-thread-anchored estimate with a ±50% band;\n"
     "at 1 thread the real Pi is probably about 2× slower than shown.", 15, color=INK)

# ------------------------------------------------------------------ B: emotion classifiers
BY = close_panel(pa) + 40
pb = panel(40, BY, W - 80, "B  Emotion classifiers: 8 models, 13 files (fp32 and int8)",
      "FER2013 PrivateTest, 3,589 faces, original 7 labels. FER+: the same faces' 10-tagger majority labels, 3,137 "
      "faces without contempt, one 7-class basis for every model. Speed: one face crop, batch 1, a fresh process per "
      "model, 20 warm-up calls, then >= 200 calls and >= 5 s (60 s at most).")
acc_rows, sp_rows = [], []
for k, label, trained, lic in CLS:
    a = ACC[k]
    f13, fp, f8 = a["fer2013"], a["ferplus"], a.get("ferplus8")
    base = k[:-5] if k.endswith("_int8") else None
    d13 = f"{100 * (f13['accuracy'] - ACC[base]['fer2013']['accuracy']):+.1f}" if base else ""
    dfp = f"{100 * (fp['accuracy'] - ACC[base]['ferplus']['accuracy']):+.1f}" if base else ""
    acc_rows.append((label, pct(f13["accuracy"]), f"{f13['macro_f1']:.3f}", pct(fp["accuracy"]), f"{fp['macro_f1']:.3f}",
                     pct(f8["accuracy"]) if f8 else "–", f"{AGREE[k]:.1f}", f"{f13['ece']:.3f}", f"{fp['ece']:.3f}",
                     f"{fp['mean_top_p']:.2f}", f"{d13} / {dfp}" if base else ""))
    e = SPC[k]
    r1, r2, r4 = run_at(e, 1), run_at(e, 2), run_at(e, 4)
    flags = ", ".join(sorted({f"{t}t {flag(r)}" for t, r in ((1, r1), (2, r2), (4, r4)) if flag(r)}))
    sp_rows.append((label, f"{p50(r1):.2f}", f"{p50(r2):.2f}", f"{p50(r4):.2f}", f"{r1['latency']['p95_ms']:.2f}",
                    pi_cell(r1), pi_cell(r4), f"{r1['rss_load_mb']:.0f}", f"{max(r['rss_peak_mb'] for r in (r1, r2, r4)):.0f}",
                    f"{e['file_mb']:.2f}", f"{e['params']:,}", trained, lic, flags))
emph = [i for i, (k, *_) in enumerate(CLS) if k == RECOMMENDED_CLS]
y_after = table(64, BY + 100, [("model", 22, "l"), ("FER2013 %", 9, "r"), ("F1", 5, "r"), ("FER+ %", 7, "r"),
                               ("F1", 5, "r"), ("FER+8 %", 7, "r"), ("agree %", 7, "r"), ("ECE 2013", 8, "r"),
                               ("ECE FER+", 8, "r"), ("top p", 5, "r"), ("int8 vs fp32 pp", 15, "r")],
                acc_rows, size=13, emph_rows=emph, title="Accuracy and calibration (macro-F1; ECE: 0 = a 70% answer is right "
                                                         "70% of the time)",
                note="FER+8: the 8-class models on all 3,153 FER+ faces with contempt. agree: the 2,114 faces where both "
                     "answer keys agree (checks/agree_rows.py, docs/VISION_BENCH.md).\n"
                     "C5 int8 is broken (17.0%): one stem channel's range swamps the int8 scale; keeping 4 stem nodes "
                     "float restores 63.4% (fp32 65.2%, 1,000 PublicTest faces). Not applied yet.\n"
                     "C7 and C8 are colour models scored on a grey test set: 'not ruled out', never ranked out on this.")
y_after = table(64, y_after + 10, [("model", 22, "l"), ("p50 1t", 6, "r"), ("2t", 6, "r"), ("4t", 6, "r"),
                                   ("p95 1t", 6, "r"), ("Pi 5 est. 1t ms", 17, "l"), ("Pi 5 est. 4t ms", 17, "l"),
                                   ("RSS load", 8, "r"), ("peak MB", 7, "r"), ("file MB", 7, "r"),
                                   ("params", 9, "r")],
                [r[:11] for r in sp_rows], size=13, emph_rows=emph,
                title="Latency (ms, laptop p50 by threads) and memory (MB, fresh process; peak = lifetime, incl. "
                      "loading)",
                note="Pi 5 est.: laptop p50 × 1.41 (±50%); int8 rows say 'needs Pi run'. Flagged loops: "
                     + "; ".join(f"{r[0]} {r[13]}" for r in sp_rows if r[13]) + ".")
y_after = table(64, y_after + 10, [("model", 22, "l"), ("trained on", 20, "l"), ("licence", 32, "l")],
                [(r[0], r[11], r[12]) for r in sp_rows], size=13, emph_rows=emph, title="Training data and licence",
                note="None is clean for a product on its training data: FER2013 has no explicit licence; RAF-DB and "
                     "AffectNet are research-only; ImageNet weights carry ImageNet's terms.")

# charts to the right of the tables
CX = 1240
items = lambda f, keys=None: [(CLS_LABEL[k], f(k), k == RECOMMENDED_CLS, None) for k in (keys or [c[0] for c in CLS])]
yb = BY + 100
col_w = 640
hbars(CX, yb, "FER2013 accuracy (%)", items(lambda k: 100 * ACC[k]["fer2013"]["accuracy"]), 100, [0, 25, 50, 75, 100],
      bar_w=300, label_w=170, sub="3,589 faces, FER2013's original 7 labels")
hbars(CX + col_w, yb, "FER+ accuracy (%), 7-class basis", items(lambda k: 100 * ACC[k]["ferplus"]["accuracy"]), 100,
      [0, 25, 50, 75, 100], bar_w=300, label_w=170, sub="3,137 faces, FER+ majority labels without contempt")
yb2 = hbars(CX + 2 * col_w, yb, "Where both keys agree (%)", items(lambda k: AGREE[k]), 100, [0, 25, 50, 75, 100],
            bar_w=300, label_w=170, sub="2,114 faces; checks/agree_rows.py (not in the JSON)")
yb2 += 26
lat_items = []
for k, label, *_ in CLS:
    r1 = run_at(SPC[k], 1)
    extra = f"Pi ≈ {r1['pi']['ms']:.1f}" if r1.get("pi") else "Pi: needs run"
    lat_items.append((label, p50(r1), k == RECOMMENDED_CLS, extra))
yb3 = hbars(CX, yb2, "Latency per face, 1 thread: laptop p50 (ms), then the Pi 5 estimate", lat_items, 35,
            [0, 10, 20, 30], bar_w=420, label_w=170, fmt=lambda v: f"{v:.2f} ms")
mem_items = [(CLS_LABEL[k], max(r["rss_peak_mb"] for r in SPC[k]["runs"]), k == RECOMMENDED_CLS,
              f"(after load {run_at(SPC[k], 1)['rss_load_mb']:.0f})") for k, *_ in CLS]
hbars(CX + 960, yb2, "Memory: process peak RSS (MB), fresh process", mem_items, 160, [0, 50, 100, 150], bar_w=420,
      label_w=170, fmt=lambda v: f"{v:.0f} MB",
      sub="every process starts at ~64 MB after its imports (Python, NumPy, ONNX Runtime, OpenCV)")
# trade-off scatter: agree-rows accuracy vs Pi 5 estimate (1 thread), fp32 models
sx, sy, swid, shgt = CX + 70, yb3 + 70, 760, 340
text(CX, yb3 + 6, "Trade-off, fp32 models: accuracy where both keys agree vs Pi 5 estimate per face (1 thread, log scale)",
     17)
text(CX, yb3 + 30, "the estimate is probably ~2× optimistic at 1 thread; the ranking by speed holds", 12, color=MUTED)
lx = lambda v: sx + swid * (math.log10(v) - 0) / (2 - 0)
ly = lambda v: sy + shgt - shgt * (v - 60) / (95 - 60)
chart_frame(sx, sy, swid, shgt, [1, 2, 5, 10, 20, 50, 100], [60, 70, 80, 90], lx, ly, lambda v: f"{v:g}",
            lambda v: f"{v:g}%", "Pi 5 estimate, ms per face (1 thread)", "accuracy where both keys agree")
for k in FP32:
    r1 = run_at(SPC[k], 1)
    vx, vy = r1["pi"]["ms"], AGREE[k]
    emphk = k == RECOMMENDED_CLS
    dot(lx(vx), ly(vy), ACCENT if emphk else "#8f8e86", r=6)
    off = {"mini_xception": (10, 6, "left"), "ferplus": (10, -22, "left"), "mobilenetv3_small": (10, -22, "left"),
           "deepface": (10, -8, "left"), "efficientnet_lite0": (10, 6, "left"), "ferplus_vgg13": (-10, -22, "right"),
           "mobilefacenet": (10, 4, "left"), "hsemotion_b0": (10, -18, "left")}[k]
    text(lx(vx) + off[0], ly(vy) + off[1], f"{CLS_LABEL[k]}  {vx:.1f} ms · {vy:.1f}%", 12, color=INK if emphk else INK2,
         align=off[2])

# ------------------------------------------------------------------ C: face detectors
CY = close_panel(pb) + 40
pc = panel(40, CY, W - 80, "C  Face detectors: 5 detectors, YuNet at four thresholds, fp32 and int8",
      "WIDER FACE validation, 3,226 images: recall by face width in the pixels the detector read (n in the table), false "
      "positives per image. Speed: frame 30 of the faces clip (640×480), fresh process per model and thread count.")
wider = [(r["key"], r["max_side"], r["score_threshold"], r) for r in R["detectors"]["runs"]]
for t in (T05, T67):
    wider += [(r["key"], r["max_side"], r["score_threshold"], r) for r in t["detectors"]["runs"]]
DET_NAME = {"yunet": "YuNet", "yunet_int8": "YuNet int8", "mediapipe": "MediaPipe BlazeFace", "ultraface": "UltraFace RFB-320",
            "retinaface": "RetinaFace mv1_0.25", "yoloface": "YOLOv8n-face"}
DET_LIC = {"yunet": "MIT", "yunet_int8": "MIT", "mediapipe": "Apache-2.0", "ultraface": "MIT", "retinaface": "MIT",
           "yoloface": "MIT file; AGPL claim"}
DET_LM = {"yunet": "5", "yunet_int8": "5", "mediapipe": "6", "ultraface": "–", "retinaface": "5", "yoloface": "–"}
order = [("yunet", 0.9), ("yunet", 0.7), ("yunet", 0.6), ("yunet", 0.5), ("yunet_int8", 0.9), ("yunet_int8", 0.5),
         ("mediapipe", 0.5), ("ultraface", 0.7), ("retinaface", 0.6), ("yoloface", 0.5)]
BINS = ["<16", "16-32", "32-64", "64-128", "128+"]
det_rows, det_emph = [], []
for key, thr in order:
    for side in (320, 640, None):
        hit = [r for k, s, t, r in wider if k == key and s == side and abs(t - thr) < 1e-9]
        if not hit:
            continue
        r = hit[0]
        sp = SPD[key]
        r1 = run_at(sp, 1, side) or run_at(sp, None, side)
        r4 = run_at(sp, 4, side)
        timed = "" if (key != "yunet" or thr == 0.9) else "*"
        name = f"{DET_NAME[key]} @{thr:g}"
        if key == "yunet" and thr == 0.7 and side == 320:
            det_emph.append(len(det_rows))
        det_rows.append((name, "native" if side is None else f"{side}",
                         *[pct(r["bins"][b]["recall"]) for b in BINS],
                         f"{r['fp_per_image']:.3f}", f"{p50(r1):.1f}{timed}" if r1 else "–",
                         f"{p50(r4):.1f}{timed}" if r4 else ("n/s" if r1 else "–"), pi_cell(r1),
                         f"{r1['rss_load_mb']:.0f}/{r1['rss_peak_mb']:.0f}" if r1 else "–",
                         f"{sp['file_mb']:.2f}", f"{sp['params']:,}" if sp.get("params") else "–", DET_LM[key],
                         DET_LIC[key]))
y_det = table(64, CY + 100, [("detector @ threshold", 25, "l"), ("size", 6, "r"), ("<16", 5, "r"), ("16-32", 5, "r"),
                             ("32-64", 5, "r"), ("64-128", 6, "r"), ("128+", 5, "r"), ("FP/img", 6, "r"),
                             ("ms 1t", 6, "r"), ("ms 4t", 6, "r"), ("Pi 5 est. 1t ms", 20, "l"),
                             ("RSS MB", 7, "r"), ("file MB", 7, "r"), ("params", 9, "r"), ("lm", 2, "r"),
                             ("licence", 20, "l")],
              det_rows, size=13, emph_rows=det_emph, title="Recall (%) by face width at the detector, false positives, "
                                                           "speed and memory",
              note="* YuNet at 0.7/0.6/0.5 was not timed separately in the benchmark (the threshold runs scored WIDER "
                   "only); its speed is the 0.9 row's. A separate timing at 0.7 gave 8.5–12 ms.\n"
                   "n/s: MediaPipe's threads are not settable. lm: landmarks. RSS: after load / process peak. "
                   "MediaPipe shrinks every frame to 128 px itself: in IRO's 640-px frame it needs a face ~64 px wide "
                   "(~1 m with a 70° lens).\n"
                   "Faces in the bins (320 px): <16 34,406 · 16-32 3,248 · 32-64 1,078 · 64-128 346 · 128+ 45. "
                   "WIDER leaves many small faces unannotated, so FP/img overstates real false alarms.")
# heatmap: 320-px (and native) rows
hm_rows = []
for key, thr in order:
    side = None if key in ("ultraface", "yoloface") else 320
    hit = [r for k, s, t, r in wider if k == key and s == side and abs(t - thr) < 1e-9][0]
    lab = f"{DET_NAME[key]} @{thr:g}" + ("  (native 640)" if key == "yoloface" else "  (native 320)" if key == "ultraface" else "")
    hm_rows.append((lab, [hit["bins"][b]["recall"] for b in BINS[1:]], key == "yunet" and thr == 0.7))
y_hm = heatmap(64, y_det + 16, "Recall by face width, at IRO's detection size (320 px) or the detector's native input",
               hm_rows, ["16–32 px", "32–64 px", "64–128 px", "128+ px"], label_w=330, cw=110,
               sub="the YuNet threshold sweep shows the gap was the threshold: 0.9 misses most small faces, 0.7 finds "
                   "about as many as RetinaFace")
# latency bars at 320, 1 thread, to the right of the table
DX = 1460
lat_det = []
for key, label in (("yunet", "YuNet"), ("yunet_int8", "YuNet int8"), ("mediapipe", "MediaPipe"),
                   ("ultraface", "UltraFace (native)"), ("retinaface", "RetinaFace"), ("yoloface", "YOLOv8n-face (native)")):
    side = None if key in ("ultraface", "yoloface") else 320
    r1 = run_at(SPD[key], 1, side) or run_at(SPD[key], None, side)
    extra = f"Pi ≈ {r1['pi']['ms']:.1f}" if r1.get("pi") else "Pi: needs run"
    lat_det.append((label, p50(r1), key == "yunet", extra))
y_dl = hbars(DX, CY + 100, "Detector latency at 320 px (or native), 1 thread: laptop p50, then the Pi 5 estimate",
             lat_det, 200, [0, 50, 100, 150, 200], bar_w=520, label_w=200, fmt=lambda v: f"{v:.1f} ms",
             sub="YuNet and MediaPipe are not scaled (OpenCV/MediaPipe): published Pi 4B YuNet is 33 ms at 320×240, "
                 "4 threads")
# at the sizes the pipeline keeps (review re-analysis, docs/VISION_BENCH.md)
kept = [("YuNet @0.7", "0.022", "82.2", "94.4", "30.8", "62.5", "76.3", "30.6"),
        ("RetinaFace @0.7", "0.026", "82.5", "93.7", "37.1", "60.7", "77.3", "41.9"),
        ("YuNet @0.9", "0.001", "–", "53.1", "–", "–", "–", "–"),
        ("YuNet @0.6", "0.044", "–", "–", "–", "–", "–", "–"),
        ("RetinaFace @0.6", "0.037", "–", "–", "–", "–", "–", "–"),
        ("RetinaFace @0.8", "0.016", "–", "–", "–", "–", "–", "–")]
table(DX, y_dl + 10, [("320 px, faces >= 20 px", 22, "l"), ("FP/img", 6, "r"), ("recall", 6, "r"), ("clean", 5, "r"),
                      ("turned", 6, "r"), ("occl.", 5, "r"), ("light", 5, "r"), ("blur", 5, "r")], kept, size=13,
      emph_rows=[0], title="At the sizes the pipeline keeps (min_face_px 40 = 20 px at 320)",
      note="Recall % by WIDER attribute. The adversarial review's dump of every detection, re-analysed with the "
           "benchmark's own match_faces (checks/review/wider_eval.py, wider_attr.py; docs/VISION_BENCH.md). It "
           "reproduces the benchmark's 0.140 and 0.130 exactly.", note_wrap=118)
# face widths IRO sees (formula, from the JSON)
fw = {(f["distance_m"], f["hfov_deg"], f["image_w_px"]): f["face_w_px"] for f in R["detectors"]["face_widths"]}
fw_rows = [(f"{d:g} m", *[f"{fw[(d, h, w)]:.0f}" for h in (70, 110) for w in (640, 320)]) for d in (0.5, 1.0, 2.0)]
table(DX + 900, y_dl + 10, [("distance", 8, "l"), ("70° 640", 7, "r"), ("70° 320", 7, "r"), ("110° 640", 8, "r"),
                            ("110° 320", 8, "r")], fw_rows, size=13,
      title="Face width IRO sees (px), computed",
      note="15 cm face, ideal lens; until IRO's lens is known.\nmin_face_px 40 reaches 1.7 m (70°); 34 reaches 2.0 m.")

# ------------------------------------------------------------------ D: person detector, whole pipeline
DY = close_panel(pc) + 40
pd_ = panel(40, DY, W - 80, "D  Person check (YOLOv8n) and the whole pipeline at IRO's settings",
      "Person: 49 demo frames that all contain a person (distant fall footage), speed on frame 30 of the faces clip. "
      "End to end: 640×480, faces at 320 px (and 640), 2 OpenCV threads, emotions 8×/s, stream 10 Hz at 800 px, "
      "clips decoded as fast as the pipeline runs.")
p_rows = []
for key, label in (("yolov8n_hailo_640", "YOLOv8n (Hailo zoo) 640"), ("yolov8n_640", "YOLOv8n 640"),
                   ("yolov8n_320", "YOLOv8n 320")):
    m = R["person"]["models"][key]
    for t in (1, 2, 4):
        r = run_at(SPP[key], t)
        p_rows.append((label if t == 1 else "", f"{m['found']}/{m['n']}" if t == 1 else "", f"{t}", f"{p50(r):.1f}",
                       f"{r['infer_latency']['p50_ms']:.1f}", pi_cell(r), f"{r['rss_load_mb']:.0f}",
                       f"{r['rss_peak_mb']:.0f}"))
y_p = table(64, DY + 100, [("model", 23, "l"), ("demo", 5, "r"), ("thr", 3, "r"), ("p50 ms", 6, "r"), ("run ms", 6, "r"),
                           ("Pi 5 est. ms", 22, "l"), ("RSS", 4, "r"), ("peak", 4, "r")], p_rows, size=13,
            emph_rows=[6], title="Person detector (whole detect call; run = session.run alone)",
            note=f"COCO val2017 mAP50-95 37.3 for YOLOv8n 640 (published: Ultralytics). Pi 5 published anchor: "
                 f"{PI['pi5_ms']:.2f} ms.\nPer call on IRO's speed frame: 1 thread 40.7 ms wall / 40.7 ms CPU; "
                 "2 threads 57.4 ms wall / 102.6 ms CPU (checks/review/cpu_person.py).")
e_rows, e_emph = [], []
runs = R["e2e"]["runs"]


def cfg_name(c):
    return Path(c).stem


def clip_name(c):
    return Path(c).stem.replace("_640x480", "")


base_ms = {(cfg_name(r["config"]), clip_name(r["clip"]), r["max_side"]): r["ms_per_frame"] for r in runs if not r["person"]}
for r in runs:
    cfg, clip = cfg_name(r["config"]), clip_name(r["clip"])
    side = "native" if r["max_side"] is None else f"{r['max_side']}"
    det, emo = r["detector_ms"].get("p50"), r["emotion_ms"].get("p50")
    person_p50 = statistics.median(r["person_ms"]) if r["person_ms"] else None
    cost = (r["ms_per_frame"] - base_ms[(cfg, clip, r["max_side"])]) if r["person"] else None
    cpu_frame = r["cpu_pct_mean"] * 10 / r["fps"]
    e_rows.append((cfg, clip, side, "every 0.5 s" if r["person"] else "–", f"{r['frames']}", f"{r['ms_per_frame']:.2f}",
                   f"{r['fps']:.1f}", f"{r['cpu_pct_mean']:.0f}", f"{cpu_frame:.1f}",
                   f"{det:.2f}" if det == det and det is not None else "–",
                   f"{emo:.2f}" if emo == emo and emo is not None else "–",
                   f"{person_p50:.1f}" if person_p50 else "–", f"+{cost:.2f}" if cost is not None else "–", flag(r)))
y_e = table(64, y_p + 10, [("config", 30, "l"), ("clip", 9, "l"), ("size", 6, "r"), ("person check", 12, "l"),
                           ("frames", 6, "r"), ("ms/frame", 8, "r"), ("fps", 6, "r"), ("CPU %", 5, "r"),
                           ("CPU ms/fr", 9, "r"), ("det p50", 7, "r"), ("emo p50", 7, "r"), ("person", 6, "r"),
                           ("check", 6, "r"), ("flag", 6, "l")],
            e_rows, size=12, title="End to end, all 32 runs (CPU %: 100 = one core; CPU ms/fr = CPU % × 10 ÷ fps)",
            note="emotion = YuNet @0.9 + deepface; emotion_fer = MediaPipe + FER-Plus (IRO's default); the configs/vision/ "
                 "ones name detector + classifier. No faces were classified at 320 px on the eldercare clip: its people "
                 "are small and far.\nMemory is not shown: the e2e runs share the benchmark's process. A fresh "
                 "process (checks/pipeline_memory.py) peaked at 164 MB for YuNet 0.7 + FER-Plus + the person check, "
                 "207 MB for MediaPipe + FER-Plus.")
# CPU per frame: the threads finding (checks/review/e2e_yunet07.py, rerun; MediaPipe from the benchmark's e2e)
mp_faces = [r for r in runs if cfg_name(r["config"]) == "emotion_fer" and clip_name(r["clip"]) == "faces"
            and r["max_side"] == 320 and not r["person"]][0]
mp_elder = [r for r in runs if cfg_name(r["config"]) == "emotion_fer" and clip_name(r["clip"]) == "eldercare"
            and r["max_side"] == 320 and not r["person"]][0]
cpu_items = [("MediaPipe + FER-Plus (today)", mp_faces["cpu_pct_mean"] * 10 / mp_faces["fps"], False, "reaches ~1 m only"),
             ("YuNet 0.7 + FER-Plus, 2 threads", 35.2, False, "IRO's opencv_threads=2"),
             ("YuNet 0.7 + FER-Plus, 1 thread", 22.5, True, "proposed")]
cpu_items2 = [("MediaPipe + FER-Plus (today)", mp_elder["cpu_pct_mean"] * 10 / mp_elder["fps"], False, None),
              ("YuNet 0.7 + FER-Plus, 2 threads", 25.1, False, None),
              ("YuNet 0.7 + FER-Plus, 1 thread", 15.4, True, None)]
EX = 1300
yc = hbars(EX, DY + 100, "CPU per frame, faces clip (CPU ms)", cpu_items, 40, [0, 10, 20, 30, 40], bar_w=420,
           label_w=260, fmt=lambda v: f"{v:.1f}",
           sub="YuNet rows: checks/review/e2e_yunet07.py, rerun; MediaPipe: the benchmark's e2e")
yc = hbars(EX, yc + 6, "CPU per frame, eldercare clip (CPU ms)", cpu_items2, 40, [0, 10, 20, 30, 40], bar_w=420,
           label_w=260, fmt=lambda v: f"{v:.1f}")
text(EX, yc + 4, "At the camera's 30 fps, 1 thread costs 0.46–0.68 laptop cores; with the\n"
     "1.8–2.2× single-core gap that is ~0.8–1.5 Pi cores (estimate), before the person\n"
     "check (~0.15–0.2), Laya and Vosk. Hence camera.fps=15 or a detection-rate limiter.", 13, color=INK)

# ------------------------------------------------------------------ E: the extra checks
EY = close_panel(pd_) + 40
pe = panel(40, EY, W - 80, "E  Checks behind the recommendation (docs/VISION_BENCH.md; scripts in checks/)",
      "Single-image probabilities as a proxy for the tracker's smoothed ones. PrivateTest only through the saved "
      "probabilities; the face-size test used PublicTest.")
gates = [("FER-Plus", "57.3", "0.909", "0.763", "0.956", "0.984", "0.876", "0.995"),
         ("FER+ VGG13", "50.2", "0.910", "0.763", "0.948", "0.985", "0.893", "0.990"),
         ("MobileNetV3-Small", "60.9", "0.730", "0.783", "0.899", "0.926", "0.945", "0.987"),
         ("Mini-Xception", "62.5", "0.716", "0.761", "0.886", "0.922", "0.915", "0.982"),
         ("EfficientNet-Lite0", "49.5", "0.793", "0.792", "0.913", "0.970", "0.973", "1.000"),
         ("HSEmotion B0", "65.6", "0.587", "0.596", "0.709", "0.848", "0.810", "0.928"),
         ("deepface", "73.5", "0.550", "0.602", "0.710", "0.668", "0.711", "0.823")]
y_g = table(64, EY + 100, [("model", 18, "l"), ("pass %", 6, "r"), ("@0.5 FER+", 9, "r"), ("FER2013", 7, "r"),
                           ("agree", 5, "r"), ("@0.85 FER+", 10, "r"), ("FER2013", 7, "r"), ("agree", 5, "r")], gates,
            size=13, emph_rows=[0],
            title="Precision at the decider's gates (non-neutral top emotion >= 0.5, and level 3 at >= 0.85)",
            note="pass %: faces whose top non-neutral emotion clears 0.5. The 45% gate in iro.toml is Laya's scene "
                 "choice, not the emotion model's (checks/review/gates2.py).")
neg = [("FER-Plus, FER+ labels", "0.81/0.89", "0.22/1.00", "0.52/0.70", "0.66/0.84"),
       ("FER-Plus, FER2013 labels", "0.44/0.73", "0.07/0.80", "0.12/0.81", "0.31/0.53"),
       ("deepface, FER+ labels", "0.54/0.49", "0.39/0.25", "0.52/0.10", "0.33/0.32"),
       ("deepface, FER2013 labels", "0.40/0.52", "0.42/0.64", "0.39/0.41", "0.36/0.44"),
       ("MobileNetV3-S, FER+ labels", "0.69/0.72", "0.56/0.43", "0.63/0.23", "0.42/0.45"),
       ("MobileNetV3-S, FER2013", "0.47/0.72", "0.49/0.93", "0.34/0.64", "0.43/0.61"),
       ("FER+ VGG13, FER+ labels", "0.60/0.95", "0.22/1.00", "0.22/0.90", "0.47/0.83"),
       ("FER+ VGG13, FER2013", "0.32/0.79", "0.07/1.00", "0.04/0.90", "0.22/0.53")]
y_n = table(64, y_g + 6, [("model, labels", 26, "l"), ("angry", 9, "r"), ("disgust", 9, "r"), ("fear", 9, "r"),
                          ("sad", 9, "r")], neg, size=13, emph_rows=[0, 1],
            title="Negative emotions at the 0.5 gate: recall / precision",
            note="FER-Plus calls sad 391× and fear 95× (FER+ labels: 384 and 83; FER2013's: 594 and 528): few false "
                 "comfort scenes, but it misses ~1/3 of sad faces.\ndeepface calls fear 424× for 83 fearful faces.")
leak = [("C2 FER-Plus", "91.0", "88.0", "87.7"), ("C4 FER+ VGG13 (trained on FER+ Train only)", "88.2", "84.8", "83.5")]
table(1240, EY + 100, [("FER+ 8-class accuracy %", 42, "l"), ("Training", 8, "r"), ("Public", 6, "r"),
                       ("Private", 7, "r")], leak, size=13, emph_rows=[0],
      title="Leakage check: FER-Plus follows the clean reference's split pattern",
      note="Training: 3,589 random rows. Leaked test rows would score near the Training figure; PrivateTest is the "
           "lowest.\nThe author's reported 87.7% matches our PrivateTest (checks/ferplus_split_check.py).",
      note_wrap=112)
SMALL_W = [48, 40, 34, 28, 24, 20, 17]
SMALL = {"FER-Plus": [88.2, 86.0, 84.5, 76.2, 55.2, 54.7, 47.6], "deepface": [59.7, 53.6, 51.0, 48.1, 45.9, 40.0, 35.4]}
gx0, gy0 = 1310, EY + 330
text(1240, EY + 266, "Small faces: FER+ accuracy when the face crop is smaller than 48 px", 17)
text(1240, EY + 290, "downscaled PublicTest crops (checks/review/facesize.py)", 12, color=MUTED)
xm2, ym2 = line_chart(gx0, gy0 + 20, 560, 230,
                      [("FER-Plus", list(zip(SMALL_W, SMALL["FER-Plus"])), ACCENT, None),
                       ("deepface", list(zip(SMALL_W, SMALL["deepface"])), SECOND, None)],
                      (16, 50), (30, 95), SMALL_W[::-1], [30, 50, 70, 90], "face crop width (px)", "FER+ accuracy %")
text(xm2(40), ym2(86.0) - 24, "FER-Plus", 12, color=INK, align="center")   # direct labels clear of the lines
text(xm2(40), ym2(53.6) + 10, "deepface", 12, color=INK, align="center")
for name, colour, k in (("FER-Plus", ACCENT, 0), ("deepface", SECOND, 1)):  # the legend (two series)
    rect(gx0 + 600, gy0 + 40 + 24 * k, 18, 4, bg=colour)
    text(gx0 + 624, gy0 + 32 + 24 * k, name, 13, color=INK)
text(gx0 + 600, gy0 + 110, "34 px costs ~1.5 points vs 40;\nbelow ~28 px FER-Plus can't read\nfaces "
     "(detecting smaller ones\nbuys nothing).", 13, color=INK2)
text(2420, EY + 100, "Training (.venv-torch, 4 threads, 112 px)", 17)
text(2420, EY + 130, "C5 MobileNetV3-Small: 9 epochs, 76 min,\n  best PublicTest 66.2%\n"
     "C6 EfficientNet-Lite0: 3 epochs, 91 min,\n  best PublicTest 61.7% (28.7 min/epoch)\n"
     "Float check before quantizing: 0.23 and\n  0.64 points from the training accuracy\n  "
     "(limit 1): normalised once, not twice.", 13, color=INK2)

# ------------------------------------------------------------------ F: recommendations for the next branch
FY = close_panel(pe) + 40
pf = panel(40, FY, W - 80, "F  Recommendation, and what the next branch (IRO as a companion) does with it",
      "A proposal: the user's consensus on docs/VISION_BENCH.md section 7 decides it. The next branch starts from the "
      "agreed settings; its roadmap is handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md.", bg=NOTE_BG)
col1 = ("The proposed vision stack (waiting for the user's consensus)\n\n"
        "1  Face detector: YuNet 2023mar at score 0.7 (not 0.9), 320 px, by default.\n"
        "   RetinaFace mv1_0.25 at 0.7 is an equal candidate the Pi run settles:\n"
        "   at the sizes the pipeline keeps they tie (FP 0.022 vs 0.026, recall 82.2 vs 82.5%);\n"
        "   YuNet is cheaper (8.5 vs 14.9 ms), RetinaFace finds more turned (37 vs 31%),\n"
        "   blurred (42 vs 31%) and large faces, and needs no OpenCV change.\n"
        "   Drop MediaPipe for IRO: it needs a face ~64 px wide in the 640 frame (~1 m).\n\n"
        "2  Settings, all set together (the detector key alone runs YuNet at MediaPipe's 0.5):\n"
        "   emotion.detector=yunet  emotion.score_threshold=0.7\n"
        "   emotion.opencv_threads=1   (35–40% less CPU per frame, 4–8% fewer fps)\n"
        "   emotion.min_face_px=34     (40 caps the reach at 1.7 m with a 70° lens)\n"
        "   person check: YOLOv8n 320, every 0.5 s, 1 ORT thread, in its own thread\n"
        "   camera.fps=15, or a detection-rate limiter (detection runs on every frame)\n\n"
        "3  Emotion model: keep FER-Plus, retire deepface.\n"
        "   FER-Plus: 92.1% where both keys agree, 88.0% on FER+; at the 0.5 gate it is right\n"
        "   91% of the time (deepface 55%); well calibrated on FER+ (ECE 0.044); 0.7 MB, 1.9 ms.\n"
        "   Trade-off: it misses ~1/3 of sad faces. deepface's wide spread is overconfidence.\n"
        "   C7 and C8 stay 'not ruled out' until a labelled colour clip is scored.\n\n"
        "4  Stay on fp32: no int8 copy built here was faster on this laptop.")
t_col1 = text(64, FY + 104, col1, 15, color=INK)
col2 = ("Before the Pi run, in this branch (if the user says yes)\n\n"
        "- Linux peak memory: read VmHWM (ru_maxrss carries the parent's peak across exec)\n"
        "- C5 int8: keep MobileNetV3-Small's 4 stem nodes in float (63.4% vs 17.0%)\n"
        "- real-time e2e rows: play clips at 30 fps, record CPU %, 1 and 2 threads, min_face_px 34\n"
        "- wording: the report's '45% gate' line, emotion.yaml's min_face_px comment\n\n"
        "The next branch: IRO as a companion (roadmap step 3, social attention)\n\n"
        "- adopt the agreed vision settings in both emotion profiles, all keys together\n"
        "- fix install_pi.sh's MediaPipe warning and the README's detector-only fallback\n"
        "- decide IRO's OpenCV: pip 5.0.0.93 was measured; apt's 4.6 may not load YuNet 2023mar\n"
        "- a detection-rate limiter: faces at 10–15 Hz, emotions 8 Hz, stream 10 Hz (~1 Pi core)\n"
        "- the person check in its own thread, so its ~80 ms Pi call never stalls the face loop\n"
        "- with a wide lens: detect faces inside the person box, at full resolution\n"
        "- the Pi run (runbook in VISION_BENCH.md section 5) once IRO is connected: real 1/2-\n"
        "  thread latencies, real-time CPU, Linux memory, and IRO's real camera settings\n"
        "- ask before any camera: a labelled colour clip (decides C7/C8), and a no-person room\n"
        "  recording at YuNet 0.7 vs 0.9 to count false faces from photos or a TV\n"
        "- memory: a 4 GB Pi cannot also hold the 3B agent (~3.5 GB used, ~0.5 GB left);\n"
        "  an 8 GB Pi fits everything with ~4.5 GB free\n\n"
        "First integrated demo (the user's roadmap): IRO notices someone, looks toward them,\n"
        "greets them once, listens, responds with an appropriate scene, and settles quietly\n"
        "when the interaction ends. Manual takeover works throughout.")
text(1660, FY + 104, col2, 15, color=INK)
# the Pi memory budget, as bars (perception measured on the laptop; Laya and the agent documented)
mb_y = t_col1["y"] + t_col1["height"] + 40
text(64, mb_y, "Pi memory budget (GB): measured perception + documented Laya and agent", 17)
budget = [("perception (YuNet 0.7 + FER-Plus + person check)", 0.164, True, "measured, laptop (Windows)"),
          ("Laya int8 decider", 0.8, False, "documented (model file)"),
          ("3B agent on Ollama (optional)", 2.5, False, "documented")]
yb_ = hbars(64, mb_y + 34, "", budget, 4.0, [0, 1, 2, 3, 4], bar_w=560, label_w=380, fmt=lambda v: f"{v:.2f} GB")
text(64, yb_ + 4, "4 GB Pi: perception + Laya ~1.0 GB (about 3 GB left); with the 3B agent ~3.5 GB (about 0.5 GB "
     "left: too tight).\n8 GB Pi: everything ~3.5 GB, about 4.5 GB left. Not counted: the OS, the body service, Vosk, "
     "camera buffers, the page cache.", 13, color=INK2)
close_panel(pf)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": EL,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "handoff" / "vision-bench-2026-11-12.excalidraw"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(doc, f, indent=1, ensure_ascii=False)
print(f"{len(EL)} elements -> {out}")
