"""Generate handoff/iro-architecture.excalidraw: the model layout and the measured numbers."""
import json
import random
import sys

random.seed(7)
EL = []
FONT = {"hand": 1, "normal": 2, "mono": 3}

COL = {
    "edge": "#a5d8ff", "body": "#b2f2bb", "laya": "#ffec99", "agent": "#eebefa", "teleop": "#ffc9c9",
    "hw": "#e9ecef", "panel": "#f8f9fa", "white": "#ffffff", "warn": "#ffd8a8",
}


def _base(kind, x, y, w, h, **kw):
    e = {"id": f"e{len(EL)}", "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
         "strokeColor": kw.get("stroke", "#1e1e1e"), "backgroundColor": kw.get("bg", "transparent"),
         "fillStyle": "solid", "strokeWidth": kw.get("sw", 2), "strokeStyle": kw.get("style", "solid"),
         "roughness": kw.get("rough", 1), "opacity": 100, "groupIds": [], "frameId": None,
         "roundness": kw.get("round", {"type": 3}), "seed": random.randint(1, 2**31 - 1), "version": 1,
         "versionNonce": random.randint(1, 2**31 - 1), "isDeleted": False, "boundElements": None,
         "updated": 1, "link": None, "locked": False}
    EL.append(e)
    return e


def text(x, y, s, size=16, font="normal", color="#1e1e1e", align="left"):
    lines = s.split("\n")
    cw = 0.6 if font == "mono" else 0.52
    w = max(len(l) for l in lines) * size * cw
    h = len(lines) * size * 1.25
    e = _base("text", x, y, w, h, stroke=color, round=None)
    e.update({"text": s, "fontSize": size, "fontFamily": FONT[font], "textAlign": align, "verticalAlign": "top",
              "containerId": None, "originalText": s, "lineHeight": 1.25, "autoResize": True})
    return e


def rect(x, y, w, h, bg="transparent", **kw):
    return _base("rectangle", x, y, w, h, bg=bg, **kw)


def box(x, y, w, h, title, body="", bg=COL["white"], size=15, title_size=18, font="normal", **kw):
    rect(x, y, w, h, bg=bg, **kw)
    text(x + 12, y + 10, title, title_size, "normal")
    if body:
        text(x + 12, y + 14 + title_size * 1.35, body, size, font)


def arrow(x1, y1, x2, y2, label=None, dashed=False, both=False, lx=None, ly=None, size=14):
    e = _base("arrow", x1, y1, abs(x2 - x1), abs(y2 - y1), style="dashed" if dashed else "solid", round={"type": 2})
    e.update({"points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None, "startBinding": None,
              "endBinding": None, "startArrowhead": "arrow" if both else None, "endArrowhead": "arrow",
              "elbowed": False})
    if label:
        text(lx if lx is not None else (x1 + x2) / 2 + 6, ly if ly is not None else (y1 + y2) / 2 - 22, label, size,
             color="#495057")


def path(pts, label=None, lx=None, ly=None, dashed=False, size=14):
    x0, y0 = pts[0]
    xs, ys = [x for x, _ in pts], [y for _, y in pts]
    e = _base("arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys), style="dashed" if dashed else "solid", round=None)
    e.update({"points": [[x - x0, y - y0] for x, y in pts], "lastCommittedPoint": None, "startBinding": None,
              "endBinding": None, "startArrowhead": None, "endArrowhead": "arrow", "elbowed": False})
    if label:
        text(lx, ly, label, size, color="#495057")


# ------------------------------------------------------------------ title
text(40, 20, "IRO autonomy: model layout and measured numbers", 34)
text(40, 68, "edgewatch branch iro-autonomy-handoff, 2026-11-09. Every number below was measured on the first laptop "
     "(Surface Laptop 3, i7-1065G7, 4 cores, Windows 11) unless marked ESTIMATE. Nothing has been measured on the Pi 5 yet.",
     16, color="#495057")

# ------------------------------------------------------------------ architecture
TOP = 130
text(40, TOP, "1  Architecture: which model runs where", 26)
Y = TOP + 50

# inputs
box(40, Y + 20, 230, 100, "USB camera", "Arducam OV9782\n640x480 @ 30 fps", bg=COL["hw"])
box(40, Y + 430, 230, 100, "2 head mics", "INMP441 (I2S)\nstereo, 48 kHz", bg=COL["hw"])
box(40, Y + 700, 230, 100, "Operator", "python -m iro teleop\nany key takes control", bg=COL["teleop"])

# edgewatch
EX, EW = 330, 470
rect(EX, Y, EW, 650, bg="#e7f5ff", style="dashed")
text(EX + 14, Y + 10, "edgewatch emotion profile (iro-perception)", 19)
text(EX + 14, Y + 36, "owns the camera; GET /state on 127.0.0.1:8765", 14, color="#495057")
box(EX + 15, Y + 70, EW - 30, 150, "Flavour A: deepface  (configs/emotion.yaml)",
    "detector  YuNet (OpenCV CNN face detector)\nemotion   deepface FER-2013 model, ONNX, ~1.5M params\n"
    "output    7 emotions\nwider spread of scores; heavier", bg=COL["edge"], size=14, title_size=16, font="mono")
box(EX + 15, Y + 235, EW - 30, 150, "Flavour B: FER-Plus  (configs/emotion_fer.yaml)",
    "detector  MediaPipe BlazeFace short range (<= 2 m)\nemotion   vicksam FER-Plus, ONNX, 0.17M params\n"
    "output    8 emotions (+ contempt)\nsurer, about 3x cheaper per frame", bg=COL["edge"], size=14, title_size=16,
    font="mono")
text(EX + 24, Y + 392, "switch: IRO_EMOTION_CONFIG in ~/.config/iro/iro.env  (installer: IRO_EMOTION=fer|deepface)", 13,
     color="#c92a2a")
box(EX + 15, Y + 425, EW - 30, 150, "Face tracks and events",
    "IoU tracking, smoothing 0.5 s, hold 0.8 s\nfaces: box, every emotion's probability,\n"
    "  dominant, confidence, for_s\nevents: face_entered, face_left,\n  emotion_change, checkin (10 s negative)",
    bg=COL["white"], size=14, title_size=16, font="mono")
text(EX + 14, Y + 600, "bench: emotion bench --states saves /state\nfor iro laya-bench to replay", 13, color="#495057")

# Laya (in edgewatch's venv)
box(EX, Y + 680, EW, 175, "Laya decision model (convaiinnovations/laya)",
    "ModernBERT-large encoder + decision head\none forward pass per typed 'choice' question\n"
    "ONNX int8 0.78 GB (fp32 1.58 GB), no PyTorch\nrun by laya_worker.py in edgewatch's venv\n"
    "JSON lines over pipes, 2 threads", bg=COL["laya"], size=14, title_size=17, font="mono")

# body service
BX, BW = 880, 560
rect(BX, Y, BW, 860, bg="#ebfbee", style="dashed")
text(BX + 14, Y + 10, "iro body service (iro-body, 127.0.0.1:8770)", 19)
text(BX + 14, Y + 36, "the only owner of the boards, mic and speaker; standard-library Python", 14, color="#495057")
box(BX + 15, Y + 70, BW - 30, 70, "Perception client", "polls /state 10x per second; faces as x, y in -1..1", bg=COL["white"],
    size=14, title_size=16)
box(BX + 15, Y + 155, BW - 30, 125, "Reflexes  (no model, < 0.2 s per poll)",
    "track the closest face: eyes, then head steps\nturn toward a voice when nobody is in view\n"
    "ack heard speech; wake phrase wakes IRO\nwithout the decider: mirror emotions, greet", bg=COL["body"], size=14,
    title_size=16)
box(BX + 15, Y + 295, BW - 30, 175, "Decider (decider.py)",
    "situation: arrived | <emotion> held 1 s | watching 15 s\n           | left after 30 s | alone 10 min\n"
    "menu: 3-5 page-8 scenes + 'nothing'\nLaya picks; top < 45%  -> reflex table's scene\n"
    "never rule: no annoyed/huff/laugh at sad, angry, scared\nstale: drop if face gone/changed or > 6 s",
    bg=COL["laya"], size=14, title_size=16, font="mono")
box(BX + 15, Y + 485, BW - 30, 85, "Voice direction (doa.py)",
    "GCC-PHAT on both mics, 128 ms windows; 3 agreeing windows\n(off until calibrated on the robot)", bg=COL["body"],
    size=14, title_size=16)
box(BX + 15, Y + 585, BW - 30, 95, "Arbiter (body.py)",
    "stop  >  teleop  >  agent  >  decider  >  reflex\nteleop holds 30 s after the last key; agent may not drive",
    bg=COL["teleop"], size=14, title_size=16)
box(BX + 15, Y + 695, BW - 30, 70, "Bridge (bridge.py)", "HMAC-signed webhook; one agent turn at a time", bg=COL["white"],
    size=14, title_size=16)
box(BX + 15, Y + 780, BW - 30, 65, "Control API", "/cmd  /state  /summary  /hear  /agent/reply  (loopback only)",
    bg=COL["white"], size=14, title_size=16)

# right column
RX, RW = 1640, 380
box(RX, Y + 20, RW, 170, "ZeroClaw agent (optional)",
    "local LLM on Ollama :11434\nqwen2.5:3b by default (~2.5 GB RAM)\nacts only through MCP tools iro__*\n"
    "off the reaction path", bg=COL["agent"], size=14, title_size=17)
box(RX, Y + 420, RW, 150, "~/pi on the robot (Vaidehi's version)",
    "Director: 25 scenes (PDF page 8)\nEyes, Head, Wheels, SoundPlayer\nVosk Listener + emotion_bank (speech)",
    bg=COL["hw"], size=14, title_size=17)
box(RX, Y + 640, 180, 110, "BODY ESP32", "wheels, head lift,\nhead turn", bg=COL["hw"], size=14, title_size=16)
box(RX + 200, Y + 640, 180, 110, "EYES ESP32", "two round\nscreens", bg=COL["hw"], size=14, title_size=16)

# arrows
arrow(270, Y + 70, EX, Y + 120, "frames")
arrow(EX + EW, Y + 500, BX + 15, Y + 105, "GET /state 10x/s", lx=EX + EW + 8, ly=Y + 330)
arrow(BX + 15, Y + 400, EX + EW, Y + 750, "situation text", both=True, lx=EX + EW + 10, ly=Y + 630)
text(EX + EW + 10, Y + 650, "-> chosen scene", 14, color="#495057")
path([(270, Y + 480), (300, Y + 480), (300, Y + 665), (845, Y + 665), (845, Y + 527), (BX + 15, Y + 527)],
     "stereo audio (arecord)", lx=480, ly=Y + 645, size=13)
path([(270, Y + 750), (290, Y + 750), (290, Y + 880), (860, Y + 880), (860, Y + 632), (BX + 15, Y + 632)],
     "teleop commands -> arbiter", lx=480, ly=Y + 885, size=13)
path([(BX + BW - 15, Y + 730), (1500, Y + 730), (1500, Y + 100), (RX, Y + 100)],
     "observations\n(webhook :8771)", lx=1452, ly=Y + 40, size=13)
path([(RX, Y + 170), (1560, Y + 170), (1560, Y + 812), (BX + BW - 15, Y + 812)],
     "MCP tools\n-> /cmd", lx=1568, ly=Y + 230, dashed=True, size=13)
path([(BX + BW - 15, Y + 632), (1600, Y + 632), (1600, Y + 520), (RX, Y + 520)],
     "scenes, looks,\nhead, stop", lx=1568, ly=Y + 560, size=13)
path([(RX, Y + 460), (1530, Y + 460), (1530, Y + 215), (BX + BW - 15, Y + 215)],
     "speech text\n(Vosk)", lx=1448, ly=Y + 400, dashed=True, size=13)
arrow(RX + 90, Y + 570, RX + 90, Y + 640, "serial 115200", lx=RX + 100, ly=Y + 590)
arrow(RX + 290, Y + 570, RX + 290, Y + 640)

# ------------------------------------------------------------------ benchmarks
BT = Y + 920
text(40, BT, "2  Measured performance and latency", 26)
text(40, BT + 40, "Laptop on battery (about 49% charge) unless noted: expect roughly 2x faster on AC. Reports: handoff/bench/.",
     16, color="#495057")

P1 = BT + 80
emo = (
    "Clip: faces_test.mp4 (29 s, 1280x720, 15 fps, from 20 test photos)\n"
    "every frame processed; 2026-11-08; battery\n\n"
    "                              deepface    FER-Plus\n"
    "detector       ms p50          42.7        10.3\n"
    "detector       ms p95          83.6        15.2\n"
    "emotion model  ms p50           9.78        5.80\n"
    "throughput     fps             11.5        21.0\n"
    "frames with a face             100%        100%\n"
    "emotion changes                  9           5\n"
    "check-ins (10 s negative)        1           0\n"
    "top probability (mean)          0.71        0.86\n"
    "spread: entropy 0..1            0.36        0.20\n"
    "seconds by emotion   happy 12, angry 7,   neutral 16,\n"
    "                     sad 5, neutral 4     happy 11\n\n"
    "the two agree on 15 of 27 seconds (agreement is not accuracy)\n"
    "earlier run (AC, low charge): detector 29.8 vs 10.5 ms,\n"
    "emotion model 6.5 vs 6.1 ms per frame (docs/EMOTION_FER.md)"
)
box(40, P1, 900, 430, "A  Emotion models: deepface vs FER-Plus", emo, bg=COL["edge"], size=15, title_size=20, font="mono")

laya = (
    "Zero-shot probe, 8 hand-written situations (2026-11-08):\n"
    "                         acceptable  median ms  confidence\n"
    "all 25 scenes, names        6/8         803       always 1.00\n"
    "all 25 + page-8 text        6/8        1595       always 1.00\n"
    "5-scene menu + text         7/8         774       0.09-0.82\n"
    "it matches words (sad -> sad, angry -> annoyed); an instruction\n"
    "not to mirror changed nothing. 25 described scenes overflow\n"
    "Laya's 192-token question budget.\n\n"
    "Decider on the clip's states (int8, 2 threads, battery):\n"
    "iro doctor, one decision        1139-1195 ms\n"
    "laya-bench, CPU free            1169-1721 ms (p50)\n"
    "laya-bench, CPU busy            5928-6405 ms\n\n"
    "Laya's answers on the clip:\n"
    "arrivals      happy 55-69%   -> Laya decides\n"
    "sad face      comfort 37%    -> unsure: table plays comfort\n"
    "angry face    nothing 34% / comfort 32% -> table: comfort\n"
    "calm watcher  listen 26%     -> unsure: nothing"
)
box(980, P1, 1040, 430, "B  Laya as the scene decider", laya, bg=COL["laya"], size=15, title_size=20, font="mono")

# latency bars
P2 = P1 + 460
rect(40, P2, 1980, 470, bg=COL["panel"])
text(52, P2 + 10, "C  Reaction latency: from what IRO sees or hears to a move (bars: 100 px = 1 s)", 20)
SCALE = 100
# each row: label, [(start s, end s, colour, dashed)], note
rows = [
    ("Face tracking step", [(0, 0.2, COL["body"], False)],
     "design: one poll (0.1 s) + the command"),
    ("Voice turn", [(0, 0.4, COL["body"], False)],
     "3 x 128 ms windows must agree (synthetic signals; real mics untested)"),
    ("Emotion -> table scene (no decider)", [(0, 0.9, COL["body"], False)],
     "edgewatch hold 0.8 s + one poll"),
    ("Emotion -> decider, CPU free", [(0, 1.8, COL["edge"], False), (1.8, 3.3, COL["laya"], False)],
     "holds 0.8 + 1.0 s, then Laya 1.2-1.7 s: about 3-3.5 s"),
    ("Emotion -> decider, Laya x2.5", [(0, 1.8, COL["edge"], False), (1.8, 5.0, COL["laya"], False)],
     "Laya 1.2-1.4 s x 2.5 (a Pi guess): 2 of 4 deepface answers dropped"),
    ("Emotion -> decider, CPU busy", [(0, 1.8, COL["edge"], False), (1.8, 7.8, COL["warn"], False)],
     "Laya ~6 s reaches the limit: 3 of 4 deepface answers dropped"),
    ("LLM agent turn (ZeroClaw)", [(0, 11.0, COL["agent"], True)],
     "ESTIMATE 20-45 s, never measured (bar cut)"),
]
X0 = 440
for i, (label, segs, note) in enumerate(rows):
    yy = P2 + 55 + i * 50
    text(52, yy + 5, label, 15)
    for a, b, color, dashed in segs:
        rect(X0 + a * SCALE, yy, (b - a) * SCALE, 32, bg=color, style="dashed" if dashed else "solid", round=None, sw=1)
    end = max(b for _, b, _, _ in segs)
    text(X0 + end * SCALE + 12, yy + 7, note, 13, color="#495057")
# axis and the stale limit
AY = P2 + 55 + len(rows) * 50 + 5
arrow(X0, AY, X0 + 14 * SCALE, AY)
for s in range(0, 15, 1):
    text(X0 + s * SCALE - 4, AY + 6, f"{s}", 12, color="#495057")
text(X0 + 14 * SCALE + 10, AY - 8, "seconds", 13, color="#495057")
sx = X0 + 1.8 * SCALE + 6.0 * SCALE  # stale limit: 6 s after the decider reads the situation (1.8 s in)
line = _base("line", sx, P2 + 45, 0, AY - P2 - 45, stroke="#e03131", style="dashed", round=None)
line.update({"points": [[0, 0], [0, AY - P2 - 45]], "lastCommittedPoint": None, "startBinding": None,
             "endBinding": None, "startArrowhead": None, "endArrowhead": None})
text(sx + 6, P2 + 40, "stale limit: 6 s after the decider reads the situation", 13, color="#e03131")

# ------------------------------------------------------------------ fall pipeline (edgewatch's other models)
P3 = P2 + 510
fall = (
    "YOLOv8n (ONNX Runtime)       65 ms/frame on 4 spinning threads, 202 ms on 1 thread\n"
    "LFM2.5-VL-450M (q4 decoder,  2.75 s to the first token; 4.8 s to narrate 3 frames;\n"
    "  q8 vision encoder)         posture 8/8, person present 8/8, on the floor 6/8\n"
    "Laya fp32 vs official laya   44/44 reference rows, largest probability difference 7e-6\n"
    "Laya int8 (MLP-out fp32)     43/44 rows; 7 questions (1,397 tokens): 7.7 s vs fp32 17.4 s (battery)\n"
    "Tracker fall rule            12 of 12 logged descents (one person, one room)\n"
    "End to end, VLM-direct (AC)  fall confirmed 7.6 s after the person reaches the floor\n"
    "End to end, with Laya        same outcomes; +19.3 s to confirm at 16% charge (not at full speed)"
)
box(40, P3, 1980, 225, "D  edgewatch fall pipeline models (HANDOFF.md, docs/LOCAL.md; same laptop)", fall, bg=COL["panel"],
    size=15, title_size=20, font="mono")

# ------------------------------------------------------------------ legend / not measured
P4 = P3 + 255
box(40, P4, 1980, 120, "Not measured yet",
    "Anything on the Pi 5: edgewatch at 640x480, Laya per decision (iro doctor times it), the Ollama model's turn, voice "
    "direction on the real mics.\nAccuracy of either emotion model on IRO's camera (no labelled clip yet). MediaPipe wheel "
    "on the Pi. ZeroClaw at runtime.", bg=COL["warn"], size=15, title_size=18)

doc = {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com", "elements": EL,
       "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"}, "files": {}}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(doc, f, indent=1, ensure_ascii=False)
print(len(EL), "elements")
