"""report.md for `bench vision`: render(results) turns vision_results.json into markdown. Pure: it reads only the
results dict and the catalog's descriptions (titles, licences, training data). Whatever a phase has not produced
says "not run"; a Pi 5 cell is an "estimate" (fp32 ONNX Runtime only) or says "needs the Pi run"."""
from __future__ import annotations

import math
import statistics
from pathlib import PureWindowsPath

from ..emotion.catalog import CLASSIFIERS, DETECTORS
from ..emotion.classifier import FERPLUS_LABELS
from .vision_metrics import ATTRIBUTE_GROUPS, WIDTH_LABELS

PHASES = ("prepare", "accuracy", "speed", "detectors", "person", "e2e", "report")
NOT_RUN = "not run"
NEEDS_PI = "needs the Pi run"
OTHER_LOAD_FLAG_PCT = 25.0      # other processes' CPU, as % of the whole machine, from which a timed row is flagged
THROTTLED_NOW = 0xF             # `vcgencmd get_throttled` bits 0-3: under-voltage, clock capped, throttled, soft temp limit
THROTTLED_SINCE_BOOT = 0xF0000  # bits 16-19: the same four, sticky since boot
FLAG_NOTE = ("Every timed loop (each speed row, each end-to-end run) records the power, the CPU frequency and the CPU "
             "use around itself, its own process's and the whole machine's; its Flag column says \"battery\" when it ran "
             f"on battery and \"other load N%\" when other processes used {OTHER_LOAD_FLAG_PCT:.0f}% of the machine or "
             "more. On a Pi each loop also records the real ARM clock before and after it (`vcgencmd measure_clock "
             "arm`, arm_mhz in vision_results.json) and `vcgencmd get_throttled` before and after it. The Flag column "
             "says \"throttled 0x…\" when the firmware reported under-voltage, a capped clock, throttling or its soft "
             "temperature limit at the end of the loop, and \"throttled during 0x…\" when such an episode began and "
             "ended inside it (a since-boot bit that was clear before the loop). A since-boot bit already set before a "
             "loop cannot show a repeat inside it. Rerun flagged rows on AC power (on a Pi: its own supply, cooled) on "
             "a quiet machine.")
COLOUR = "not ruled out: colour models scored on a grey test set"
MINI_XCEPTION = ("Mini-Xception's published 66% was chosen on PublicTest+PrivateTest, so its PrivateTest score here "
                 "is slightly optimistic.")
RANK_NOTE = ("Ranks are by macro-F1 within each label set; there is no combined rank. Each label set favours the models "
             "trained on it: FER+ the FER+-trained C2 and C4, FER2013 the FER2013-trained C1, C3, C5 and C6.")
DETECTOR_DATA = {"yunet": "WIDER FACE", "ultraface": "WIDER FACE", "retinaface": "WIDER FACE", "yoloface": "WIDER FACE",
                 "mediapipe": "Google's own data, per its model card"}          # by DetectorSpec.kind
PERSON_TERMS = ("COCO", "AGPL-3.0 (Ultralytics)")                               # YOLOv8n: trained on, licence
ATTRIBUTE_LABELS = {"all": "All kept", "clean": "Clean", "pose_atypical": "Turned", "occlusion_partial": "Partly hidden",
                    "occlusion_heavy": "Heavily hidden", "illumination_extreme": "Extreme light", "blur_heavy": "Heavy blur",
                    "expression_exaggerated": "Exaggerated expression"}             # vision_metrics.ATTRIBUTE_GROUPS
TRAINING_DATA = (
    ("FER2013", "no explicit licence (Kaggle competition data built from web-scraped images; research use; kept in "
                "data/ only)"),
    ("FER+ labels", "MIT (Microsoft)"),
    ("RAF-DB", "research-only (non-commercial, by agreement)"),
    ("AffectNet", "research-only (non-commercial, by agreement)"),
    ("ImageNet", "ImageNet terms of access (research, non-commercial)"),
    ("WIDER FACE", "research-only"),
    ("COCO", "annotations CC BY 4.0, images under Flickr's terms"),
)
CANDIDATES = {"deepface": "C1", "ferplus": "C2", "mini_xception": "C3", "ferplus_vgg13": "C4", "mobilenetv3_small": "C5",
              "efficientnet_lite0": "C6", "mobilefacenet": "C7", "hsemotion_b0": "C8", "yunet": "D1", "mediapipe": "D2",
              "ultraface": "D3", "retinaface": "D4", "yoloface": "D5", "yolov8n_hailo_640": "P1", "yolov8n_640": "P1",
              "yolov8n_320": "P1"}


def _num(x, nd=1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def _pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _int(x) -> str:
    return "–" if x is None else f"{x:,}"


def _known(x) -> str:
    return "unknown" if x is None else str(x)


def _table(headers: list[str], rows: list[list]) -> list[str]:
    def cell(c):
        return str(c).replace("|", "/").replace("\n", " ")
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *("| " + " | ".join(cell(c) for c in r) + " |" for r in rows)]


def _phase(results: dict, name: str) -> dict:
    p = results.get(name)
    return p if isinstance(p, dict) else {}


def _why(results: dict, name: str) -> str:
    p = _phase(results, name)
    if p.get("error"):
        return f"{NOT_RUN}: the {name} phase failed ({p['error']})"[:400]
    return f"{NOT_RUN}: {p['not_run']}" if p.get("not_run") else f"{NOT_RUN} (the {name} phase)"


def _bits(value) -> int | None:
    try:
        return int(str(value), 16)
    except ValueError:
        return None


def _throttled(loop: dict) -> str | None:
    """'throttled 0x…' when `vcgencmd get_throttled` has a current-state bit set at the end of the loop; 'throttled
    during 0x…' when a since-boot bit clear before the loop is set after it: an episode that ended inside it."""
    after, before = _bits(loop.get("throttled")), _bits(loop.get("throttled_before"))
    if after is None:
        return None
    if after & THROTTLED_NOW:
        return f"throttled {loop['throttled']}"
    if before is not None and after & THROTTLED_SINCE_BOOT & ~before:
        return f"throttled during {loop['throttled']}"
    return None


def _flag(loop: dict | None) -> str:
    """What made a timed loop's numbers doubtful: battery power, other load of OTHER_LOAD_FLAG_PCT or more, or a Pi
    throttled at its end or during it."""
    loop = loop or {}
    flags = ["battery"] if loop.get("on_ac") is False else []
    other = loop.get("other_cpu_pct")
    if other is not None and other >= OTHER_LOAD_FLAG_PCT:
        flags.append(f"other load {other:.0f}%")
    throttled = _throttled(loop)
    if throttled:
        flags.append(throttled)
    return "; ".join(flags) or "–"


def _status(entry: dict) -> str | None:
    if "missing" in entry:
        return f"missing: {entry['missing']}"
    if entry.get("error"):
        return f"error: {entry['error']}"[:300]
    return None


def _name(key: str) -> str:
    tag = CANDIDATES.get(key.removesuffix("_int8"))
    return f"{tag} {key}" if tag else key


def _fp32(key: str) -> str | None:
    return key.removesuffix("_int8") if key.endswith("_int8") else None


def _colour(key: str) -> bool:
    return key in CLASSIFIERS and CLASSIFIERS[key].colour == "rgb"


def pi_model(results: dict) -> str | None:
    """The Raspberry Pi the speed phase ran on, else None. On a Pi the latencies are its own, not estimates."""
    model = str(((_phase(results, "speed").get("conditions") or {}).get("pi") or {}).get("model") or "")
    return model if "Raspberry Pi" in model else None


def _pi_cell(results: dict, run: dict) -> str:
    if pi_model(results):
        p50 = (run.get("latency") or {}).get("p50_ms")
        return "–" if p50 is None else f"{_num(p50, 2)} measured on the Pi"
    pi = run.get("pi")
    return f"{pi['ms']:.1f} ({pi['low']:.1f}–{pi['high']:.1f}) estimate" if pi else NEEDS_PI


def _pi_header(results: dict) -> str:
    if pi_model(results):
        return "Pi 5 p50 ms (measured on the Pi)"
    threads = (_phase(results, "report").get("pi") or {}).get("anchor_threads", 4)
    return f"Pi 5 p50 ms (anchored at {threads} threads)"


def _timing(results: dict) -> str:
    t = (_phase(results, "speed").get("settings") or {}).get("timing")
    if not t:
        return "The timing settings were not recorded."
    return (f"Timing per model and thread count: {t.get('warmup')} warm-up calls, then calls until at least "
            f"{t.get('min_runs')} calls and {t.get('min_seconds')} s, or {t.get('max_seconds')} s at most; n is the "
            "number of timed calls.")


def _size(side) -> str:
    return "native" if side is None else f"{side} px"


def _speedup(key: str, run: dict, entries: dict) -> str:
    base = _fp32(key)
    if not base:
        return "–"
    fp = next((x for x in (entries.get(base) or {}).get("runs", []) if not x.get("error")
               and (x.get("threads"), x.get("max_side")) == (run.get("threads"), run.get("max_side"))), {})
    a, b = (fp.get("latency") or {}).get("p50_ms"), (run.get("latency") or {}).get("p50_ms")
    return f"{a / b:.2f}× vs {base}" if a and b else f"no {base} run"


def _speed_table(results: dict, entries: dict, first: str, side: bool = False, infer: bool = False) -> list[str]:
    headers = [first, *(["Detect size"] if side else []), "Threads", "p50 ms", "p95 ms", "mean ms", "n",
               *(["session.run p50 ms"] if infer else []), "RSS after imports MB", "RSS after load MB",
               "Process peak RSS MB (lifetime, incl. loading)", _pi_header(results), "int8 speed-up", "Flag"]
    rows = []
    for key, e in entries.items():
        if _status(e):
            rows.append([_name(key), _status(e), *["–"] * (len(headers) - 2)])
            continue
        for run in e.get("runs", []):
            cells = [_name(key), *([_size(run.get("max_side"))] if side else []),
                     "not settable" if run.get("threads") is None else run["threads"]]
            if _status(run):
                rows.append([*cells, _status(run), *["–"] * (len(headers) - len(cells) - 1)])
                continue
            lat = run.get("latency") or {}
            rows.append([*cells, _num(lat.get("p50_ms"), 2), _num(lat.get("p95_ms"), 2), _num(lat.get("mean_ms"), 2),
                         lat.get("n", "–"), *([_num((run.get("infer_latency") or {}).get("p50_ms"), 2)] if infer else []),
                         _num(run.get("rss_import_mb"), 0), _num(run.get("rss_load_mb"), 0), _num(run.get("rss_peak_mb"), 0),
                         _pi_cell(results, run), _speedup(key, run, entries), _flag(run.get("loop"))])
    return _table(headers, rows)


def _files_table(keys, entries: dict, catalog: dict, first: str, extra: dict) -> list[str]:
    """File, parameters, precision and runtime per model, then `extra` ({header: fn(spec)}) and the licence."""
    rows = []
    for key in keys:
        e, s = entries.get(key) or {}, catalog.get(key)
        rows.append([_name(key), _num(e.get("file_mb"), 2), _int(e.get("params")), getattr(s, "precision", "–"),
                     getattr(s, "runtime", "–"), *(fn(s) if s else "–" for fn in extra.values()),
                     getattr(s, "licence", "–")])
    return _table([first, "File MB", "Parameters", "Precision", "Runtime", *extra, "Licence"], rows)


# ---------------------------------------------------------------- the sections

def _conditions(r: dict) -> list[str]:
    lines = []
    for name in PHASES:
        p = _phase(r, name)
        c = p.get("conditions")
        if not c:
            lines.append(f"- **{name}** {NOT_RUN}")
            continue
        power, pi, v = c.get("power") or {}, c.get("pi") or {}, c.get("versions") or {}
        plug = {True: "AC", False: "battery"}.get(power.get("on_ac"), "no power sensor")
        if power.get("battery_pct") is not None:
            plug += f", battery {_num(power['battery_pct'], 0)}%"
        if power.get("plan"):
            plug += f", plan {power['plan']}"
        versions = ", ".join(f"{k} {v[k]}" for k in ("python", "numpy", "onnxruntime", "opencv", "mediapipe") if v.get(k))
        wall = f", {_num(p['wall_s'], 0)} s" if p.get("wall_s") is not None else ""
        board = "Pi" if "Raspberry Pi" in str(pi.get("model") or "") else "System"   # governor and page size on Linux too
        lines.append(f"- **{name}** {_known(c.get('time'))}{wall}: {_known(c.get('host'))} ({_known(c.get('platform'))}, "
                     f"{_known(c.get('machine'))}), {_known(c.get('cpu_model'))}, {_known(c.get('cores_physical'))} cores "
                     f"/ {_known(c.get('cores_logical'))} logical, {_num(c.get('ram_gb'))} GB RAM; power {plug}; CPU load "
                     f"{_num(c.get('cpu_load_pct'))}% before the phase; {versions}; "
                     + ((f"{board}: " + ", ".join(f"{k} {pi[k]}" for k in pi)) if pi else "no Pi sensors")
                     + (f" ({NOT_RUN}: {p['not_run']})" if p.get("not_run") else "")
                     + (f" (error: {p['error']}; the traceback is in vision_results.json)" if p.get("error") else ""))
    return [*lines, "", FLAG_NOTE]


def _ranks(acc: dict, label_set: str) -> dict:
    """1 = the best macro-F1 on one label set ("fer2013" or "ferplus"); the colour models are not ranked."""
    f1 = {k: m[label_set]["macro_f1"] for k, m in acc.items() if label_set in m and not _colour(k)}
    return {k: i + 1 for i, k in enumerate(sorted(f1, key=lambda k: -f1[k]))}


def _int8_accuracy(key: str, acc: dict) -> str:
    base = _fp32(key)
    if not base:
        return "–"
    fp, m = acc.get(base) or {}, acc[key]
    if "fer2013" not in fp:
        return f"no {base} result"
    return (f"FER2013 {100 * (m['fer2013']['accuracy'] - fp['fer2013']['accuracy']):+.1f} pp, "
            f"FER+ {100 * (m['ferplus']['accuracy'] - fp['ferplus']['accuracy']):+.1f} pp")


def _ferplus_rows(acc: dict, basis: str) -> int | None:
    """How many FER+ rows a basis scored ("ferplus": the common 7-class one; "ferplus8": the 8-class models' own)."""
    return next((m[basis]["n"] for m in acc.values() if basis in m), None)


def _rank_note(acc: dict) -> str:
    n7, n8 = _ferplus_rows(acc, "ferplus"), _ferplus_rows(acc, "ferplus8")
    note = (f"{RANK_NOTE} FER+ scores every model on one common basis: the {_int(n7)} rows FER+ kept that are not "
            "contempt, over 7 classes (an 8-class model's contempt column is dropped and each row renormalised), so 7- "
            "and 8-class models are ranked on the same rows and classes.")
    if n8 is not None:
        note += (f" The FER+ 8-class columns score the 8-class models on all {_int(n8)} rows FER+ kept, over 8 classes "
                 "with contempt; they are not ranked.")
    return note


def _classifiers(r: dict) -> list[str]:
    acc = _phase(r, "accuracy").get("models") or {}
    spd = _phase(r, "speed").get("classifiers") or {}
    lines = []
    if acc:
        ranks = {s: _ranks(acc, s) for s in ("fer2013", "ferplus")}
        lines += [f"FER2013 PrivateTest ({_int(_phase(r, 'accuracy').get('rows'))} faces, the original 7 labels) and the "
                  f"FER+ majority labels of the same rows ({_int(_ferplus_rows(acc, 'ferplus'))} faces without contempt, "
                  "7 classes, for every model).", ""]
        headers = ["Model", "FER2013 macro-F1 rank", "FER+ macro-F1 rank", "FER2013 accuracy", "FER2013 macro-F1",
                   "FER+ accuracy", "FER+ macro-F1", "FER+ faces", "FER+ 8-class accuracy", "FER+ 8-class macro-F1",
                   "int8 vs fp32"]
        rows, quality = [], []
        for key, m in acc.items():
            if _status(m):
                rows.append([_name(key), _status(m), *["–"] * (len(headers) - 2)])
                continue
            a, b, c = m["fer2013"], m["ferplus"], m.get("ferplus8") or {}
            rank = (COLOUR, COLOUR) if _colour(key) else (ranks["fer2013"][key], ranks["ferplus"][key])
            rows.append([_name(key), *rank, _pct(a["accuracy"]), _num(a["macro_f1"], 3), _pct(b["accuracy"]),
                         _num(b["macro_f1"], 3), b["n"], _pct(c.get("accuracy")), _num(c.get("macro_f1"), 3),
                         _int8_accuracy(key, acc)])
            quality.append([_name(key), *(_num(s[f], 3) for s in (a, b)
                                          for f in ("mean_top_p", "mean_norm_entropy", "ece"))])
        lines += _table(headers, rows)
        lines += ["", _rank_note(acc)]
        lines += ["", "Score quality (Laya reads the whole score list; IRO's decider acts on an emotion a face has held for "
                  "1 s at a confidence of 0.5 or more, and its reflexes need 0.55, per iro-autonomy/configs/iro.toml):", ""]
        lines += _table(["Model", "FER2013 mean top p", "FER2013 norm. entropy", "FER2013 ECE", "FER+ mean top p",
                         "FER+ norm. entropy", "FER+ ECE"], quality)
        lines += ["", "- Normalised entropy: each face's entropy over the classes divided by ln(classes), averaged: 0 "
                  "puts all the probability on one class, 1 spreads it evenly.",
                  "- ECE (expected calibration error): the faces binned by top probability into 15 equal-width bins; the "
                  "gap between each bin's accuracy and its mean top probability, weighted by its share of the faces: 0 "
                  "means a 70% answer is right 70% of the time."]
    else:
        lines.append(f"Accuracy: {_why(r, 'accuracy')}")
    lines.append("")
    if spd:
        lines += ["Speed (batch 1: one face crop from the faces clip, resized by each model) and memory, each model "
                  f"in a fresh process. {_timing(r)}", "", *_speed_table(r, spd, "Model")]
    else:
        lines.append(f"Speed and memory: {_why(r, 'speed')}")
    keys = list(dict.fromkeys([*acc, *spd]))
    if keys:
        lines += ["", *_files_table(keys, spd, CLASSIFIERS, "Model", {"Trained on": lambda s: s.trained_on})]
    return [*lines, "", MINI_XCEPTION,
            f"C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) expect colour, aligned, higher-resolution "
            f"faces, so they carry \"{COLOUR}\" instead of a rank.", "",
            "### Training data and its terms", "",
            "As recorded in the design and research notes; recheck before any product use.", "",
            *_table(["Training data", "Terms"], [list(row) for row in TRAINING_DATA])]


def _per_class(r: dict) -> list[str]:
    acc = {k: m for k, m in (_phase(r, "accuracy").get("models") or {}).items() if "fer2013" in m}
    if not acc:
        return [_why(r, "accuracy")]
    labels = list(next(iter(acc.values()))["fer2013"]["per_class_recall"])
    lines = ["Recall per class, FER2013 (original labels):", ""]
    lines += _table(["Model", *labels], [[_name(k), *(_pct(m["fer2013"]["per_class_recall"].get(c)) for c in labels)]
                                         for k, m in acc.items()])
    plus = list(next(iter(acc.values()))["ferplus"]["per_class_recall"])
    lines += ["", "Recall per class, FER+ majority labels, the common 7-class basis (rows without contempt; an 8-class "
              "model's contempt column dropped):", ""]
    lines += _table(["Model", *plus], [[_name(k), *(_pct(m["ferplus"]["per_class_recall"].get(c)) for c in plus)]
                                       for k, m in acc.items()])
    eight = {k: m for k, m in acc.items() if "ferplus8" in m}
    if eight:
        lines += ["", "Recall per class, FER+ majority labels, the 8-class models on all 8 classes (not ranked):", ""]
        lines += _table(["Model", *FERPLUS_LABELS], [[_name(k), *(_pct(m["ferplus8"]["per_class_recall"].get(c))
                                                                  for c in FERPLUS_LABELS)] for k, m in eight.items()])
    for k, m in acc.items():
        for title, s in (("FER2013", m["fer2013"]), ("FER+", m["ferplus"]),
                         *((("FER+ 8-class", m["ferplus8"]),) if "ferplus8" in m else ())):
            labs = list(s["per_class_recall"])
            lines += ["", f"#### {_name(k)}, {title}: confusion matrix (rows: true label, columns: predicted)", ""]
            lines += _table(["true \\ predicted", *labs], [[lab, *row] for lab, row in zip(labs, s["confusion"])])
    return lines


def _overall(bins: dict) -> float | None:
    n = sum(b["n"] for b in bins.values() if b.get("n"))
    return sum(b["recall"] * b["n"] for b in bins.values() if b.get("n")) / n if n else None


def _detector_label(x: dict) -> str:
    key, threshold = x.get("key") or x["detector"], x.get("threshold")
    if threshold is None:
        return _name(key)
    return f"{_name(key)} @ {threshold:g}" + (" (int8 score shift)" if key.endswith("_int8") else "")


def _int8_recall(x: dict, runs: list[dict]) -> str:
    base = _fp32(x["key"])
    if not base:
        return "–"
    fp = next((y for y in runs if y.get("key") == base and y.get("threshold") is None and "bins" in y
               and y.get("max_side") == x.get("max_side")), None)
    if fp is None or _overall(fp["bins"]) is None or _overall(x["bins"]) is None:
        return f"no {base} result"
    return f"{100 * (_overall(x['bins']) - _overall(fp['bins'])):+.1f} pp recall"


def _attributes(det: dict, runs: list[dict]) -> list[str]:
    """Recall by WIDER attribute over the faces the pipeline would keep, for the runs that measured it."""
    measured = [x for x in runs if x.get("attributes") and not _status(x)]
    if not measured:
        return []
    rows = []
    for x in measured:
        threshold, groups = x.get("score_threshold"), x["attributes"]
        cells = [f"{_pct(groups[g]['recall'])} ({groups[g]['n']})" if (groups.get(g) or {}).get("n") else "–"
                 for g in ATTRIBUTE_GROUPS]
        rows.append([_detector_label(x), _size(x.get("max_side")), "–" if threshold is None else f"{threshold:g}",
                     _num(x.get("attributes_min_px"), 0), *cells])
    return ["", f"Recall by WIDER attribute, over the faces the pipeline would keep: at least {det.get('min_face_px')} px "
                "(min_face_px) in IRO's 640×480 frame, which is the Min face px column in the pixels each detector read "
                "(n in brackets). Clean: sharp or normally blurred, normal light, nothing covering the face, a typical "
                "pose. Turned: an atypical pose.", "",
            *_table(["Detector", "Detect size", "Score threshold", "Min face px",
                     *(ATTRIBUTE_LABELS[g] for g in ATTRIBUTE_GROUPS)], rows)]


def _detectors(r: dict) -> list[str]:
    det = _phase(r, "detectors")
    runs, spd = det.get("runs") or [], _phase(r, "speed").get("detectors") or {}
    lines = []
    if runs:
        limit = f", the first {det['limit']}" if det.get("limit") else ""
        lines += [f"WIDER FACE validation ({_int(det.get('images_total'))} images{limit}): recall by face width in the "
                  "pixels the detector read (n in brackets), and false positives per image.", ""]
        headers = ["Detector", "Detect size", "Score threshold", *WIDTH_LABELS, "All faces", "FP / image", "int8 vs fp32"]
        rows = []
        for x in runs:
            if _status(x):
                rows.append([_detector_label(x), _status(x), *["–"] * (len(headers) - 2)])
                continue
            bins = x.get("bins") or {}
            cells = [f"{_pct(bins[b]['recall'])} ({bins[b]['n']})" if bins.get(b, {}).get("n") else "–"
                     for b in WIDTH_LABELS]
            threshold = x.get("score_threshold")
            rows.append([_detector_label(x), _size(x.get("max_side")), "–" if threshold is None else f"{threshold:g}",
                         *cells, _pct(_overall(bins)), _num(x.get("fp_per_image"), 3), _int8_recall(x, runs)])
        lines += _table(headers, rows)
        lines += _attributes(det, runs)
    else:
        lines.append(f"WIDER FACE: {_why(r, 'detectors')}")
    lines.append("")
    if spd:
        lines += [f"Speed (frame 30 of the faces clip, 640×480) and memory, each model in a fresh process. {_timing(r)}",
                  "", *_speed_table(r, spd, "Detector", side=True)]
    else:
        lines.append(f"Speed and memory: {_why(r, 'speed')}")
    keys = list(dict.fromkeys([*(x.get("key") or x["detector"] for x in runs), *spd]))
    if keys:
        lines += ["", *_files_table(keys, spd, DETECTORS, "Detector", {
            "Landmarks": lambda s: s.landmarks, "Trained on": lambda s: DETECTOR_DATA.get(s.kind, "–")})]
    return lines


def _face_widths(r: dict) -> list[str]:
    rows = _phase(r, "detectors").get("face_widths") or []
    if not rows:
        return [_why(r, "detectors")]
    fovs, widths, dists = (list(dict.fromkeys(x[k] for x in rows)) for k in ("hfov_deg", "image_w_px", "distance_m"))
    px = {(x["distance_m"], x["hfov_deg"], x["image_w_px"]): x["face_w_px"] for x in rows}
    return ["Computed, not measured: width = image width / (2 × tan(field of view / 2)) × 0.15 m / distance, the "
            "pixels a 15 cm wide face spans for an ideal (pinhole) lens with the face square to it, in IRO's 640×480 "
            "frame and at the 320-px detection size, for a 70° and a 110° horizontal field of view until IRO's lens is "
            "known. Read them against the WIDER bins above.", "",
            *_table(["Distance", *(f"{f}° lens, {w} px wide" for f in fovs for w in widths)],
                    [[f"{d:g} m", *(_num(px.get((d, f, w)), 0) for f in fovs for w in widths)] for d in dists])]


def _person(r: dict) -> list[str]:
    per = _phase(r, "person")
    models, published = per.get("models") or {}, per.get("published") or {}
    spd = _phase(r, "speed").get("person") or {}
    if not models and not spd:
        return [_why(r, "person")]
    rows = []
    for k in dict.fromkeys([*models, *spd]):
        m = models.get(k)
        recall = (_status(m) or f"{m['found']}/{m['n']}") if m else _why(r, "person")
        coco = f"{published[k]['coco_map50_95']} (published: {published[k]['source']})" if k in published else "–"
        rows.append([_name(k), coco, recall, *PERSON_TERMS])
    lines = ["Demo recall: the demo frames in which a person was found. Every one contains a person, so it says "
             "nothing about false alarms.", "",
             *_table(["Model", "COCO val2017 mAP50-95", "Demo recall", "Trained on", "Licence"], rows), ""]
    if spd:
        lines += [f"Speed on frame 30 of the faces clip (the whole detect call, and session.run alone). {_timing(r)}", "",
                  *_speed_table(r, spd, "Model", infer=True)]
    else:
        lines.append(f"Speed and memory: {_why(r, 'speed')}")
    return lines


def _e2e(r: dict) -> list[str]:
    runs = _phase(r, "e2e").get("runs") or []
    if not runs:
        return [_why(r, "e2e")]
    lines = _e2e_throughput([x for x in runs if not x.get("realtime")])
    return lines + _e2e_realtime([x for x in runs if x.get("realtime")])


def _check(x: dict) -> str:
    """An e2e row's person check: the model, how often and, where recorded, on how many threads."""
    if not x.get("person"):
        return "–"
    n = x.get("person_threads")
    return f"{x['person']} every {x['every_s']:g} s" + (f", {n} thread{'' if n == 1 else 's'}" if n else "")


def _e2e_realtime(runs: list[dict]) -> list[str]:
    if not runs:
        return []
    headers = ["Config", "Clip", "Detect max side", "OpenCV threads", "min_face_px", "Person check", "Frames read",
               "Frames skipped", "CPU % (100 = one core)", "CPU ms per camera frame", "Detector p50 ms",
               "Emotion p50 ms", "Person p50 ms", "Flag"]
    rows = []
    for x in sorted(runs, key=lambda x: (x["config"], x["clip"], x.get("opencv_threads") or 0, bool(x.get("person")))):
        cells = [PureWindowsPath(x["config"]).stem, PureWindowsPath(x["clip"]).stem, _size(x.get("max_side")),
                 _known(x.get("opencv_threads")), _known(x.get("min_face_px")), _check(x)]
        if _status(x):
            rows.append([*cells, _status(x), *["–"] * (len(headers) - len(cells) - 1)])
            continue
        seen, cpu, wall = x["frames"] + (x.get("dropped") or 0), x.get("cpu_s"), x.get("wall_s")
        person = x.get("person_ms") or []
        rows.append([*cells, x["frames"], x.get("dropped") or 0,
                     _num(100 * cpu / wall, 0) if cpu is not None and wall else "–",
                     _num(1000 * cpu / seen, 2) if cpu is not None and seen else "–",
                     _num((x.get("detector_ms") or {}).get("p50"), 2), _num((x.get("emotion_ms") or {}).get("p50"), 2),
                     _num(statistics.median(person), 2) if person else "–", _flag(x.get("loop"))])
    return ["", "Real time, as IRO's camera delivers frames: each clip played at 30 fps, IRO's camera rate, whatever its "
                "own rate (a 15-fps clip plays at twice its speed), with the same settings, and a frame the pipeline is "
                "too late for skipped, as from a live camera. CPU % is the pipeline's process "
                "over the clip (100 = one core); CPU ms per camera frame spreads that CPU time over every frame of the "
                "clip, read or skipped. It includes decoding the file, skipped frames too, and leaves out the "
                "dashboard's HTTP API, which the benchmark does not start. The thread count is OpenCV's (YuNet) and the "
                "ONNX Runtime face detector's (RetinaFace); MediaPipe keeps its own threads, and the emotion model its "
                "1. The person check, where a row has one, runs in the pipeline's own thread, as in the throughput "
                "rows, so a frame it delays is skipped; in a thread of its own, as proposed for IRO, the pipeline "
                "would read some of those frames and use a little more CPU than shown. Compare its skipped frames "
                "with the row above it.", "", *_table(headers, rows)]


def _e2e_throughput(runs: list[dict]) -> list[str]:
    if not runs:
        return []
    base = {(x["config"], x["clip"], x.get("max_side")): x for x in runs if x.get("person") is None and not _status(x)}
    headers = ["Config", "Clip", "Detect max side", "Person check", "Frames", "ms / frame", "fps", "CPU % (100 = one core)",
               "Detector p50 ms", "Emotion p50 ms", "Person p50 ms", "Check cost ms / frame", "Flag"]
    rows = []
    for x in sorted(runs, key=lambda x: (x["config"], x["clip"], x.get("max_side") or 0, x.get("person") is not None)):
        cells = [PureWindowsPath(x["config"]).stem, PureWindowsPath(x["clip"]).stem, _size(x.get("max_side")),
                 _check(x)]
        if _status(x):
            rows.append([*cells, _status(x), *["–"] * (len(headers) - len(cells) - 1)])
            continue
        b = base.get((x["config"], x["clip"], x.get("max_side")))
        cost = f"{x['ms_per_frame'] - b['ms_per_frame']:+.2f}" if x.get("person") and b else "–"
        person = x.get("person_ms") or []
        rows.append([*cells, x["frames"], _num(x["ms_per_frame"], 2), _num(x["fps"], 1), _num(x.get("cpu_pct_mean"), 0),
                     _num((x.get("detector_ms") or {}).get("p50"), 2), _num((x.get("emotion_ms") or {}).get("p50"), 2),
                     _num(statistics.median(person), 2) if person else "–", cost, _flag(x.get("loop"))])
    return ["IRO's camera-service settings (iro-autonomy/systemd/iro-perception.service): 640×480 at 30 fps, faces "
            "detected at 320 px on the long side (and at 640 px for comparison; UltraFace and YOLO-face take a fixed "
            "input, so they run once, at their native size), 2 OpenCV threads, emotions classified 8 times a second, "
            "and the dashboard stream JPEG-encoded 10 times a second at 800 px at most. Clips are decoded as fast as "
            "the pipeline runs. The runs share the benchmark's process, so their memory is not shown here: the "
            "per-model figures above come from fresh processes.", "",
            *_table(headers, rows)]


def _pi_method(r: dict) -> list[str]:
    pi = _phase(r, "report").get("pi") or {}
    spin_off = ([f"- For comparison, not used for the factor: {pi['anchor']} through OrtDetector (spinning off, as the "
                 f"person check runs beside the pipeline), session.run p50 {pi['anchor_spin_off_ms']:.2f} ms at "
                 f"{pi['anchor_threads']} threads."] if pi.get("anchor_spin_off_ms") else [])
    if _flag(pi.get("anchor_loop")) != "–":
        spin_off.append(f"- The anchor's own timing is flagged ({_flag(pi.get('anchor_loop'))}), and every Pi estimate in "
                        "this report inherits it: rerun the speed phase on AC power on a quiet machine.")
    if pi_model(r):
        line = (f"Measured on the Pi itself ({pi_model(r)}): every latency above is this Pi's own, so no factor or band "
                "applies.")
        if pi.get("anchor_ms"):
            line += (f" Its {pi['anchor']} session.run p50 at {pi['anchor_threads']} threads, with ONNX Runtime's default "
                     f"settings (spinning on), was {pi['anchor_ms']:.2f} ms; Ultralytics publish {pi['pi5_ms']} ms.")
        return [line, *spin_off]
    if not pi.get("factor"):
        why = pi.get("anchor_status") or (f"the speed phase has not timed {pi.get('anchor')} at "
                                          f"{pi.get('anchor_threads')} threads" if pi else "the report phase has not run")
        return [f"{NOT_RUN}: {why}"]
    return [f"- Anchor: Ultralytics' published Pi 5 time for YOLOv8n on ONNX Runtime, fp32, 640 px: {pi['pi5_ms']} ms.",
            f"- This machine: {pi['anchor']} at {pi['anchor_threads']} threads, session.run alone, with ONNX Runtime's "
            f"default settings (spinning on) as Ultralytics ran it: p50 {pi['anchor_ms']:.2f} ms.",
            *spin_off,
            f"- Factor: {pi['pi5_ms']} / {pi['anchor_ms']:.2f} = {pi['factor']:.2f}. Every fp32 ONNX Runtime p50 is "
            f"multiplied by it at every thread count (anchored at {pi['anchor_threads']} threads), given a "
            f"±{pi['band']:.0%} band and labelled \"estimate\".",
            "- The factor scales whole calls (preprocessing, session.run and decoding), while the anchor is session.run "
            "alone.",
            f"- int8, OpenCV (YuNet) and MediaPipe (BlazeFace) cells say \"{NEEDS_PI}\": laptop-to-Pi ratios for such "
            "runtimes range from 0.6× to 5.7× in published comparisons (collected in the Pi research note, "
            "docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-pi5.md, not measured here), too wide to "
            "scale."]


def _waits(r: dict) -> list[str]:
    spd = _phase(r, "speed")
    pending = [_name(k) for g in ("classifiers", "detectors", "person") for k, e in (spd.get(g) or {}).items()
               if "runs" in e and (e.get("precision"), e.get("runtime")) != ("fp32", "ort")]
    measured = ", ".join(pending) if pending else (_why(r, "speed") if not spd or spd.get("not_run") else "none")
    pi_run = ([] if pi_model(r) else  # on the Pi itself nothing waits for the Pi run
              [f"- **The Pi run** (the same command on IRO's Pi 5): the YuNet and BlazeFace speeds and every int8 speed. "
               f"Measured here but not scaled: {measured}."])
    return [*pi_run,
            f"- **A colour test set:** C7 (mobilefacenet, mobilefacenet_int8) and C8 (hsemotion_b0) are {COLOUR}. Any "
            "choice involving them stays provisional until a labelled colour set (for example a recording on IRO's "
            "camera) is added through the same command.",
            "- **IRO's real camera settings** (lens and field of view, resolution, exposure, mounting) come later, when "
            "the user connects to IRO's Pi directly or remotely. Until then the end-to-end runs use the settings in "
            "iro-autonomy/systemd/iro-perception.service and the face widths assume a 70° or a 110° lens; the same "
            "command reruns with the real ones."]


SECTIONS = (("1. Conditions", _conditions), ("2. Emotion classifiers", _classifiers),
            ("3. Per-class recall and confusion matrices", _per_class), ("4. Face detectors", _detectors),
            ("5. Face width IRO sees", _face_widths), ("6. Person detector", _person), ("7. End to end", _e2e),
            ("8. How the Pi estimates were made", _pi_method),
            ("9. What waits for the Pi run and for a colour test set", _waits))


def render(results: dict) -> str:
    out = ["# IRO vision benchmark", "",
           "Every number was measured on the machine described under Conditions, except figures marked \"published\" "
           "(taken from their sources), Pi 5 figures marked \"estimate\", and the face widths in section 5, which are "
           "computed from a formula.", ""]
    for title, fn in SECTIONS:
        out += [f"## {title}", "", *fn(results), ""]
    return "\n".join(out).rstrip() + "\n"
