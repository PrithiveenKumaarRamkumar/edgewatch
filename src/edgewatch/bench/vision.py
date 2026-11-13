"""`bench vision`: the IRO vision benchmark, one phase at a time, into one folder.

  prepare    the catalog's model files, FER2013 + FER+, WIDER FACE validation, the two 640x480 clips and the
             speed inputs; whatever is already present and verified is kept
  accuracy   every classifier on FER2013's PrivateTest rows (the only place they are read), on both label sets
  speed      every model in a fresh process (vision_worker) at each thread count, and the Pi anchor
  detectors  WIDER FACE recall by face width and false positives per image, at each detection size
  person     YOLOv8n's recall on the demo frames, beside Ultralytics' published COCO figure
  e2e        whole pipelines on the clips with IRO's camera-service settings, with and without the person check
  report     the Pi estimates (fp32 ONNX Runtime only) and report.md

After each phase its results merge into <out>/vision_results.json (written atomically), so phases can be rerun into
the same --out. A model whose file is missing is recorded as {"missing": how}, one that fails as {"error": ...}; a
phase whose data is missing says why it did not run, and a phase that raises records {"error", "traceback"} while
the run goes on. Every phase records the machine's conditions() and its wall time."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import psutil

from ..config import Settings
from ..emotion.catalog import CLASSIFIERS, DETECTORS, PERSON, PI5_YOLOV8N_ONNX_MS, PUBLISHED, fetch, needed
from ..emotion.faces import make_detector
from ..emotion.onnx_classifier import classifier_for
from ..perception.ort_detector import OrtDetector
from . import write_manifest
from .dataset import load_samples
from .sysmon import cpu_temp_c, throttled
from .vision_data import (WIDER_GT_MEMBER, WIDER_IMAGES_PREFIX, load_fer, make_clip_640x480, prepare_fer, prepare_wider,
                          read_wider_gt, speed_inputs)
from .vision_e2e import run_pipeline
from .vision_metrics import (evaluate_detector, face_width_table, person_recall, score_fer2013, score_ferplus,
                             score_ferplus8)
from .vision_report import PHASES, pi_model, render
from .vision_speed import count_params, detector_ecfg, measure

NATIVE = ("ultraface", "yoloface")      # fixed-input detectors: detect_max_side does not apply
IRO_FRAME_HW = (480, 640)               # IRO's camera frame (iro-perception.service), where min_face_px applies
DEMO_SAMPLES = "data/demo/samples.jsonl"
FACES_CLIP = "faces_640x480.mp4"
CLIP_SOURCES = {FACES_CLIP: ["handoff/assets/faces_test.mp4"],
                "eldercare_640x480.mp4": ["~/Downloads/VisionLearning_Project.mp4",
                                          "handoff/assets/VisionLearning_Project.mp4"]}
INSTALL = "python -m edgewatch emotion install --catalog"
# the vision keys each phase reads (besides data_dir, models_dir and yolo_dir), kept in its results entry
PHASE_SETTINGS = {"prepare": ("classifiers", "detectors", "person"), "accuracy": ("classifiers", "threads", "accuracy"),
                  "speed": ("classifiers", "detectors", "person", "threads", "detector_sides", "timing", "pi"),
                  "detectors": ("detectors", "threads", "detector_sides", "wider"), "person": ("person", "threads"),
                  "e2e": ("e2e",), "report": ("pi",)}


# ---------------------------------------------------------------- conditions and Pi estimates

def _safe(fn, default=None):
    try:
        return fn()
    except Exception:  # a sensor, file or package this machine does not have
        return default


def _read(path: str) -> str | None:
    def read():
        with open(path) as f:
            return f.read().strip("\x00\n ") or None
    return _safe(read)


def _cpu_model() -> str | None:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    for line in (_read("/proc/cpuinfo") or "").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    if shutil.which("lscpu"):  # a Pi's cpuinfo names no model; lscpu says Cortex-A76
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _ort():
    from .. import winrt

    return winrt.import_onnxruntime()


def _power_plan() -> str | None:
    """Windows' active power plan (`powercfg /getactivescheme`, a signed Windows tool), e.g. "Balanced"; None elsewhere."""
    if sys.platform != "win32" or not shutil.which("powercfg"):
        return None
    out = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True, errors="replace",
                         timeout=10).stdout.strip()
    name = out.rsplit("(", 1)[-1].rstrip(")").strip() if out.endswith(")") else out   # "...GUID: <guid>  (Balanced)"
    return name or None


def conditions() -> dict:
    """The machine and its state now. Power is None without a battery sensor, its plan None off Windows; `pi` holds
    only what can be read. Each timed loop records its own power and load besides (sysmon.LoopConditions)."""
    from importlib.metadata import version

    battery = _safe(lambda: psutil.sensors_battery())
    ram = _safe(lambda: psutil.virtual_memory().total)
    pi = {"model": _read("/proc/device-tree/model"), "temp_c": cpu_temp_c(), "throttled": throttled(),
          "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
          "page_size": _safe(lambda: os.sysconf("SC_PAGE_SIZE"))}
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": _safe(platform.node), "platform": _safe(platform.platform),
            "machine": _safe(platform.machine), "cpu_model": _safe(_cpu_model),
            "cores_physical": _safe(lambda: psutil.cpu_count(logical=False)), "cores_logical": _safe(psutil.cpu_count),
            "ram_gb": round(ram / 1e9, 1) if ram else None,
            "power": {"on_ac": getattr(battery, "power_plugged", None),
                      "battery_pct": _safe(lambda: round(float(battery.percent), 1)) if battery else None,
                      "plan": _safe(_power_plan)},
            "cpu_load_pct": _safe(lambda: psutil.cpu_percent(interval=1.0)),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "onnxruntime": _safe(lambda: _ort().__version__), "opencv": cv2.__version__,
                         "mediapipe": _safe(lambda: version("mediapipe"))},
            "pi": {k: v for k, v in pi.items() if v is not None}}


def pi_estimate(p50_ms, precision, runtime, factor, band=0.5) -> dict | None:
    """A Pi 5 figure scaled from this machine's p50, only for fp32 on ONNX Runtime and only with an anchor factor.
    Anything else is None, which the report shows as "needs the Pi run"."""
    if p50_ms is None or factor is None or precision != "fp32" or runtime != "ort":
        return None
    ms = p50_ms * factor
    return {"ms": ms, "low": ms * (1 - band), "high": ms * (1 + band)}


# ---------------------------------------------------------------- the run

def run(settings, bcfg: dict, out: Path) -> dict:
    vcfg = bcfg["vision"]
    phases = {"prepare": phase_prepare, "accuracy": phase_accuracy, "speed": phase_speed,
              "detectors": phase_detectors, "person": phase_person, "e2e": phase_e2e, "report": phase_report}
    unknown = [p for p in vcfg["phases"] if p not in phases]
    if unknown:
        raise ValueError(f"unknown vision phase(s) {unknown}; the phases are {', '.join(PHASES)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, "vision", settings, bcfg)
    _safe(lambda: _ort().set_default_logger_severity(3))   # errors only: MobileFaceNet warns once per initializer
    path = out / "vision_results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in vcfg["phases"]:
        print(f"\n== vision {name}", flush=True)
        entry = results[name] = {   # a rerun replaces the whole entry; the report phase renders its own entry too
            "conditions": conditions(),
            "settings": {k: vcfg.get(k) for k in ("data_dir", "models_dir", "yolo_dir", *PHASE_SETTINGS[name])}}
        t0 = time.perf_counter()
        try:
            entry.update(phases[name](settings, vcfg, results, out))
        except Exception as e:      # one phase failing never ends the run: the error is its entry, the next phase runs
            entry.update(error=f"{type(e).__name__}: {e}",
                         traceback="".join(traceback.format_exception(type(e), e, e.__traceback__, limit=-8)))
            print(entry["traceback"], end="", flush=True)
        entry["wall_s"] = round(time.perf_counter() - t0, 1)
        _save(path, results)
        print(f"== vision {name}: {entry['wall_s']} s" + (f", not run: {entry['not_run']}" if entry.get("not_run") else "")
              + (f", error: {entry['error']}" if entry.get("error") else ""), flush=True)
    return results


def _save(path: Path, results: dict) -> None:
    """Write the results through a temporary file in the same folder, so a write cut short never tears the file
    the next run reads."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _dirs(settings, vcfg) -> tuple[Path, Path, Path]:
    return settings.path(vcfg["models_dir"]), settings.path(vcfg["yolo_dir"]), settings.path(vcfg["data_dir"])


def _how(f) -> str:
    return f.how or INSTALL


def _try(fn, *args) -> dict:
    try:
        return fn(*args)
    except Exception as e:  # one model or input failing never stops the phase
        return {"error": f"{type(e).__name__}: {e}"}


def variant(name: str) -> tuple[str, float | None]:
    """'yunet_int8@0.5' -> ('yunet_int8', 0.5): the same detector with its score threshold overridden."""
    key, sep, threshold = str(name).partition("@")
    return key, (float(threshold) if sep else None)


def _sides(key: str, sides) -> list:
    return [None] if DETECTORS[key].kind in NATIVE else list(sides)


def _clip_ok(path: Path) -> bool:
    cap = cv2.VideoCapture(str(path))
    try:
        return cap.isOpened() and (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (640, 480)
    finally:
        cap.release()


def _make_clip(src: Path, dst: Path) -> dict:
    part = dst.with_name(dst.stem + ".part" + dst.suffix)   # a conversion cut short never takes the final name
    make_clip_640x480(src, part)
    part.replace(dst)
    return {"clip": str(dst), "source": str(src), "skipped": False}


def _wider_ok(root: Path) -> bool:
    gt = root / WIDER_GT_MEMBER
    return gt.exists() and all((root / WIDER_IMAGES_PREFIX / w.path).exists() for w in read_wider_gt(gt))


# ---------------------------------------------------------------- the phases: (settings, vcfg, results, out) -> dict

def phase_prepare(settings, vcfg, results, out) -> dict:
    models_dir, yolo_dir, data = _dirs(settings, vcfg)
    wanted = {k: CLASSIFIERS[k].file for k in vcfg["classifiers"]}
    wanted.update({k: DETECTORS[k].file for k in dict.fromkeys(variant(d)[0] for d in vcfg["detectors"])})
    files = {}
    for key, f in wanted.items():  # fetch verifies a present file and downloads a missing one that has a URL
        present = f.urls or (models_dir / f.name).exists()
        files[key] = _try(lambda f: {"file": fetch(f, models_dir).name}, f) if present else {"missing": f.how}
    for key in vcfg["person"]:
        f = PERSON[key]
        files[key] = {"file": f.name} if (yolo_dir / f.name).exists() else {"missing": f.how}
    for key, entry in files.items():
        print(f"  {key}: {entry}", flush=True)
    npz, wider, speed = data / "fer2013.npz", data / "wider", data / "speed"
    fer = ({"npz": str(npz), "skipped": True} if _safe(lambda: load_fer(npz)) is not None
           else _try(lambda: {"npz": str(prepare_fer(data)), "skipped": False}))
    wd = ({"dir": str(wider), "skipped": True} if _safe(lambda: _wider_ok(wider), False)
          else _try(lambda: {"dir": str(prepare_wider(data)), "skipped": False}))
    clips = {}
    for name, sources in CLIP_SOURCES.items():
        dst = data / "clips" / name
        found = [p for p in (settings.path(Path(s).expanduser()) for s in sources) if p.exists()]
        if dst.exists() and _clip_ok(dst):
            clips[name] = {"clip": str(dst), "skipped": True}
        elif not found:
            clips[name] = {"missing": f"none of {', '.join(sources)} exists"}
        else:
            clips[name] = _try(_make_clip, found[0], dst)
    frame, face = speed / "frame.npy", speed / "face.npy"
    if _safe(lambda: np.load(frame).ndim == np.load(face).ndim == 3, False):
        inputs = {"frame": str(frame), "face": str(face), "skipped": True}
    else:
        inputs = _try(lambda: dict(zip(("frame", "face"), map(str, speed_inputs(data / "clips" / FACES_CLIP, speed))),
                                   skipped=False))
    print(f"  fer {fer}\n  wider {wd}\n  clips {clips}\n  speed inputs {inputs}", flush=True)
    return {"files": files, "fer": fer, "wider": wd, "clips": clips, "speed_inputs": inputs}


def phase_accuracy(settings, vcfg, results, out) -> dict:
    models_dir, _, data_dir = _dirs(settings, vcfg)
    npz = data_dir / "fer2013.npz"
    if not npz.exists():
        return {"not_run": f"{npz} missing: run the prepare phase"}
    data = load_fer(npz)
    rows = data.rows("PrivateTest")                     # the one place the benchmark reads PrivateTest
    batch, threads = int(vcfg["accuracy"]["batch"]), max(vcfg["threads"])
    kept: dict[str, tuple[np.ndarray, tuple]] = {}      # each model's PrivateTest probabilities, saved below

    def score(key):
        t0 = time.perf_counter()
        model = classifier_for(key, models_dir, threads)
        probs = np.concatenate([model.predict([cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in data.pixels[rows[i:i + batch]]])
                                for i in range(0, len(rows), batch)])
        kept[key] = (probs, tuple(model.labels))
        scores = {"fer2013": score_fer2013(probs, model.labels, data, rows),
                  "ferplus": score_ferplus(probs, model.labels, data, rows)}   # one 7-class basis for every model
        if "contempt" in model.labels:                                          # and an 8-class model's own figures
            scores["ferplus8"] = score_ferplus8(probs, model.labels, data, rows)
        return {**scores, "seconds": round(time.perf_counter() - t0, 1)}

    models = {}
    for key in vcfg["classifiers"]:
        f = CLASSIFIERS[key].file
        m = models[key] = _try(score, key) if (models_dir / f.name).exists() else {"missing": _how(f)}
        print(f"  {key}: " + (f"FER2013 {m['fer2013']['accuracy']:.3f}, FER+ {m['ferplus']['accuracy']:.3f}"
                              if "fer2013" in m else str(m)), flush=True)
    return {"rows": int(len(rows)), "models": models, "probs": _try(_save_probs, out / "accuracy_probs.npz", rows, kept)}


def _save_probs(path: Path, rows: np.ndarray, kept: dict) -> dict:
    """<model> -> its (rows, classes) PrivateTest probabilities, <model>.labels -> its class order, and rows -> the
    fer2013.npz row of each, so a later metric change never needs to run the models on PrivateTest again."""
    arrays = {"rows": np.asarray(rows, np.int64)}
    for key, (probs, labels) in kept.items():
        arrays[key] = np.asarray(probs, np.float32)
        arrays[f"{key}.labels"] = np.asarray(labels, dtype=str)
    tmp = path.with_name(path.stem + ".part.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    return {"file": path.name, "models": list(kept)}


def phase_speed(settings, vcfg, results, out) -> dict:
    models_dir, yolo_dir, data_dir = _dirs(settings, vcfg)
    frame, face = data_dir / "speed" / "frame.npy", data_dir / "speed" / "face.npy"
    if not (frame.exists() and face.exists()):
        return {"not_run": f"{frame.parent} has no frame.npy and face.npy: run the prepare phase"}
    base = {"timing": vcfg["timing"], "models_dir": str(models_dir), "yolo_dir": str(yolo_dir)}
    threads, sides = list(vcfg["threads"]), list(vcfg["detector_sides"])

    def timed(what, key, f, folder, precision, runtime, plan, npy):
        path = folder / f.name
        if not path.exists():
            return {"missing": _how(f)}
        runs = []
        for side, t in plan:   # a run that fails becomes an error row; the model's other runs and the phase go on
            r = _try(measure, {**base, "what": what, "key": key, "threads": t, "max_side": side, "input_npy": str(npy)})
            runs.append({**r, "threads": t, "max_side": side})
            print(f"  {what} {key} side={side} threads={t}: "
                  + (f"p50 {r['latency']['p50_ms']:.2f} ms" if r.get("latency") else f"error {r.get('error')}"), flush=True)
        return {"precision": precision, "runtime": runtime, "file": f.name, "file_mb": round(path.stat().st_size / 1e6, 3),
                "params": _safe(lambda: count_params(path)), "runs": runs}

    def detector_plan(key):
        return [(s, t) for s in _sides(key, sides) for t in ([None] if DETECTORS[key].kind == "mediapipe" else threads)]

    classifiers = {k: timed("classifier", k, CLASSIFIERS[k].file, models_dir, CLASSIFIERS[k].precision,
                            CLASSIFIERS[k].runtime, [(None, t) for t in threads], face) for k in vcfg["classifiers"]}
    detectors = {k: timed("detector", k, DETECTORS[k].file, models_dir, DETECTORS[k].precision, DETECTORS[k].runtime,
                          detector_plan(k), frame)
                 for k in dict.fromkeys(d for d in vcfg["detectors"] if "@" not in d)}  # latency ignores the threshold
    person = {k: timed("person", k, PERSON[k], yolo_dir, "fp32", "ort", [(None, t) for t in threads], frame)
              for k in vcfg["person"]}
    return {"classifiers": classifiers, "detectors": detectors, "person": person,
            "anchor": _anchor(person, vcfg["pi"], base, yolo_dir), "inputs": {"frame": str(frame), "face": str(face)}}


def _anchor(person: dict, pcfg: dict, base: dict, yolo_dir: Path) -> dict:
    """The Pi factor's denominator: the anchor model's session.run p50 at the anchor thread count with ONNX Runtime's
    default settings (spinning on), as Ultralytics timed the Pi: a raw `onnx` job on the file. The person run's
    session.run p50 at the same thread count (OrtDetector: spinning off, as the person check runs) is kept beside it
    as spin_off_p50_ms, for the report; it is not used for the factor."""
    key, threads = pcfg["anchor"], int(pcfg["anchor_threads"])
    path = yolo_dir / PERSON[key].name
    spin_off = next((r for r in (person.get(key) or {}).get("runs", []) if r.get("threads") == threads
                     and not r.get("error")), {})
    out = {"key": key, "threads": threads, "settings": "ONNX Runtime defaults (spinning on)",
           "spin_off_p50_ms": (spin_off.get("infer_latency") or {}).get("p50_ms")}
    if not path.exists():
        return {**out, "missing": PERSON[key].how}
    run = _try(measure, {**base, "what": "onnx", "key": key, "path": str(path), "threads": threads, "max_side": None})
    infer = run.get("infer_latency") or {}
    if run.get("error") or infer.get("p50_ms") is None:
        return {**out, "error": run.get("error") or "no session.run timing"}
    return {**out, "infer_p50_ms": infer["p50_ms"], "loop": run.get("loop")}


def phase_detectors(settings, vcfg, results, out) -> dict:
    models_dir, _, data_dir = _dirs(settings, vcfg)
    root = data_dir / "wider"
    gt_path, images = root / WIDER_GT_MEMBER, root / WIDER_IMAGES_PREFIX
    widths = face_width_table()
    if not (gt_path.exists() and images.is_dir()):
        return {"not_run": f"{root} has no WIDER FACE validation set: run the prepare phase", "face_widths": widths}
    gt = read_wider_gt(gt_path)
    wcfg = vcfg.get("wider") or {}
    limit, min_face_px = wcfg.get("limit"), wcfg.get("min_face_px")
    threads = max(vcfg["threads"])

    def evaluate(key, side, threshold):
        ecfg = detector_ecfg(key, side, None if DETECTORS[key].kind == "mediapipe" else threads)
        if threshold is not None:
            ecfg["score_threshold"] = threshold
        det = make_detector(ecfg, models_dir)
        try:   # the threshold the detector used: the variant's, else its own default
            # the pipeline's min_face_px is in IRO's 640x480 frame; recall by attribute counts in the detector's pixels
            floor = None if min_face_px is None else float(min_face_px) * det.input_scale(*IRO_FRAME_HW)
            return {**evaluate_detector(det, images, gt, limit, min_px=floor),
                    "score_threshold": getattr(det, "score_threshold", None)}
        finally:
            getattr(det, "close", lambda: None)()

    runs = []
    for name in vcfg["detectors"]:
        key, threshold = variant(name)
        f = DETECTORS[key].file
        if not (models_dir / f.name).exists():
            runs.append({"detector": name, "key": key, "threshold": threshold, "missing": _how(f)})
            continue
        for side in _sides(key, vcfg["detector_sides"]):
            r = _try(evaluate, key, side, threshold)
            runs.append({"detector": name, "key": key, "threshold": threshold, "max_side": side, **r})
            print(f"  {name} side={side}: " + (f"{r['faces']} faces, FP/image {r['fp_per_image']:.3f}" if "faces" in r
                                               else str(r)), flush=True)
    return {"images_total": len(gt), "limit": limit, "min_face_px": min_face_px, "runs": runs, "face_widths": widths}


def _imread(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"cannot read {path}")
    return img


def phase_person(settings, vcfg, results, out) -> dict:
    _, yolo_dir, _ = _dirs(settings, vcfg)
    samples = settings.path(DEMO_SAMPLES)
    try:
        paths = [s.images[0] for s in load_samples(samples)]   # one frame per sample: the first of its images
    except (OSError, ValueError) as e:
        return {"not_run": f"{e} (python -m edgewatch demo-set)", "published": PUBLISHED}

    def recall(path):
        det = OrtDetector(path, threads=max(vcfg["threads"]))
        return person_recall(lambda p: det.detect(_imread(p)), paths)

    models = {}
    for key in vcfg["person"]:
        path = yolo_dir / PERSON[key].name
        models[key] = _try(recall, path) if path.exists() else {"missing": PERSON[key].how}
        print(f"  {key}: {models[key]}", flush=True)
    return {"samples": str(samples), "models": models, "published": PUBLISHED}


def _e2e_ecfg(settings, config) -> dict:
    return Settings.load(settings.path(config), root=settings.root).pipeline.get("emotion") or {}


def _e2e_missing(settings, config, clip: Path, check, yolo_dir: Path) -> str | None:
    if not clip.exists():
        return f"{clip}: run the prepare phase"
    try:
        ecfg = _e2e_ecfg(settings, config)
    except OSError as e:
        return str(e)
    models_dir = settings.path(ecfg.get("models_dir", "models/emotion"))
    absent = [f for f in needed(ecfg) if not (models_dir / f.name).exists()]
    if absent:
        return _how(absent[0])
    if check and not (yolo_dir / PERSON[check["model"]].name).exists():
        return PERSON[check["model"]].how
    return None


def phase_e2e(settings, vcfg, results, out) -> dict:
    e = vcfg["e2e"]
    _, yolo_dir, _ = _dirs(settings, vcfg)
    clips = [settings.path(c) for c in e["clips"]]
    if not any(c.exists() for c in clips):
        return {"not_run": f"none of the clips exists ({', '.join(map(str, clips))}): run the prepare phase"}
    check = e.get("person_check") or {}
    rt = e.get("realtime") or {}         # real time: each clip at IRO's 30 fps, at each thread count
    plan = [(c, None) for c in e["configs"]] + [(c, check) for c in check.get("configs", [])]
    rcheck = rt.get("person_check") or {}   # and question 2's settings in full: with the person check
    rplan = ([(c, None, rt.get("opencv_threads", [1])) for c in rt.get("configs", [])]
             + [(c, rcheck, rcheck.get("opencv_threads", [1])) for c in rcheck.get("configs", [])])
    runs = []

    def native(config) -> bool:          # a fixed input: run once, at its native size
        return _safe(lambda: _e2e_ecfg(settings, config).get("detector", "yunet")) in NATIVE

    def one(config, clip, row: dict, pc, name: str, **kw) -> dict:
        try:
            missing = _e2e_missing(settings, config, clip, pc, yolo_dir)
        except Exception as ex:  # an unreadable config is that run's error; the phase goes on
            return {**row, "error": f"{type(ex).__name__}: {ex}"}
        if missing:
            return {**row, "missing": missing}
        person = yolo_dir / PERSON[pc["model"]].name if pc else None
        r = _try(lambda: run_pipeline(settings.path(config), clip, settings.root, out / "e2e" / name, row["max_side"],
                                      person, row["every_s"] or 0.5, **kw))
        print(f"  {name}: " + (str(r) if r.get("error") else f"{r.get('ms_per_frame')} ms/frame, {r.get('fps')} fps"
                                + (f", {r['cpu_s']} s CPU" if r.get("cpu_s") is not None else "")), flush=True)
        return {**r, **row}

    for clip in clips:
        for config, pc in plan:
            for side in ([None] if native(config) else e["max_sides"]):
                row = {"config": str(config), "clip": str(clip), "max_side": side,
                       "person": pc["model"] if pc else None, "every_s": float(pc.get("every_s", 0.5)) if pc else None}
                name = f"{Path(config).stem}-{clip.stem}-{side or 'native'}" + ("-person" if pc else "")
                runs.append(one(config, clip, row, pc, name))
        for config, pc, threads in rplan:
            side = None if native(config) else rt.get("max_side", 320)
            kw = {"person_threads": int(pc["threads"])} if pc and pc.get("threads") is not None else {}
            for t in threads:
                row = {"config": str(config), "clip": str(clip), "max_side": side,
                       "person": pc["model"] if pc else None, "every_s": float(pc.get("every_s", 0.5)) if pc else None,
                       "realtime": True, "opencv_threads": t, "min_face_px": rt.get("min_face_px"), **kw}
                name = f"{Path(config).stem}-{clip.stem}-{side or 'native'}-realtime-{t}t" + ("-person" if pc else "")
                runs.append(one(config, clip, row, pc, name, realtime=True, opencv_threads=t,
                                min_face_px=rt.get("min_face_px"), **kw))
    return {"runs": runs}


def phase_report(settings, vcfg, results, out) -> dict:
    pcfg = vcfg["pi"]
    speed = results.get("speed") or {}
    anchor = speed.get("anchor") or {}
    ms = anchor.get("infer_p50_ms")
    on_pi = pi_model(results)                       # timed on a Pi: its latencies are its own, nothing to scale
    factor = PI5_YOLOV8N_ONNX_MS / ms if ms and not on_pi else None
    band = float(pcfg.get("band", 0.5))
    for group in ("classifiers", "detectors", "person"):    # the 4-thread factor scales every thread count
        for entry in (speed.get(group) or {}).values():
            for r in entry.get("runs", []):
                r["pi"] = pi_estimate((r.get("latency") or {}).get("p50_ms"), entry.get("precision"),
                                      entry.get("runtime"), factor, band)
    mine = {"pi": {"anchor": anchor.get("key", pcfg["anchor"]),
                   "anchor_threads": anchor.get("threads", pcfg["anchor_threads"]),
                   "anchor_ms": ms, "anchor_spin_off_ms": anchor.get("spin_off_p50_ms"), "anchor_loop": anchor.get("loop"),
                   "pi5_ms": PI5_YOLOV8N_ONNX_MS, "factor": factor, "band": band,
                   "anchor_status": anchor.get("missing") or anchor.get("error"), "measured_on": on_pi}}
    results.setdefault("report", {}).update(mine)
    (out / "report.md").write_text(render(results), encoding="utf-8")
    print(f"  report: {out / 'report.md'}", flush=True)
    return mine
