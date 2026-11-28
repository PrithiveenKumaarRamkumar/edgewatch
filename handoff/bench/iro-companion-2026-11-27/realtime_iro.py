"""Real-time CPU cost of IRO's new vision settings (iro_fer / iro_deepface), on this machine.

Run from the repo root with the edgewatch venv:
    .venv/Scripts/python handoff/bench/iro-companion-2026-11-27/realtime_iro.py [--out DIR]
Plays the faces clip and the eldercare clip (halved to 15 fps) at their own rate, dropping late frames like a live camera.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from edgewatch.bench.vision_data import make_clip_640x480  # noqa: E402
from edgewatch.config import Settings  # noqa: E402
from edgewatch.emotion.pipeline import EmotionPipeline  # noqa: E402

PROFILES = ["iro_fer", "iro_deepface"]
OVERRIDES = ["camera.realtime_files=true", "camera.drop_late_frames=true", "emotion.describe.vlm=none"]  # each clip plays at its own rate


def make_clips() -> dict[str, Path]:
    data = ROOT / "data" / "iro_companion"
    elder_src = Path.home() / "Downloads" / "VisionLearning_Project.mp4"
    if not elder_src.exists():
        elder_src = ROOT / "handoff" / "assets" / "VisionLearning_Project.mp4"
    clips = {"faces": (ROOT / "handoff/assets/faces_test.mp4", data / "faces_640x480.mp4")}
    out = {}
    for name, (src, dst) in clips.items():
        if not dst.exists():
            make_clip_640x480(src, dst)
        out[name] = dst
    full = data / "eldercare_640x480.mp4"
    if not full.exists():
        make_clip_640x480(elder_src, full)
    half = data / "eldercare_640x480_15fps.mp4"
    if not half.exists():
        halve_fps(full, half)
    out["eldercare_15fps"] = half
    return out


def halve_fps(src: Path, dst: Path) -> None:
    """Keep every other frame of a 30 fps clip, written at 15 fps: the same duration, as IRO's capped camera delivers."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps / 2, (640, 480))
    if not w.isOpened():
        raise RuntimeError(f"cannot write {dst}")
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 2 == 0:
            w.write(frame)
        i += 1
    cap.release(); w.release()


def bg_memory() -> dict:
    """Working set of Chrome and Edge processes, as other load to record."""
    tot: dict[str, float] = {}
    for p in psutil.process_iter(["name", "memory_info"]):
        n = (p.info["name"] or "").lower()
        for key in ("chrome", "msedge"):
            if n.startswith(key) and p.info["memory_info"]:
                tot[key] = tot.get(key, 0) + p.info["memory_info"].rss / 1e9
    return {k: round(v, 2) for k, v in tot.items()}


def conditions() -> dict:
    b = psutil.sensors_battery()
    return {"power_plugged": None if b is None else b.power_plugged,
            "battery_percent": None if b is None else b.percent,
            "other_cpu_percent_3s": psutil.cpu_percent(interval=3),
            "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
            "background_rss_gb": bg_memory()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    out_dir = Path(ap.parse_args().out)
    import cv2
    import numpy
    from edgewatch.winrt import import_onnxruntime
    onnxruntime = import_onnxruntime()

    plan = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True).stdout.strip()
    versions = {"python": platform.python_version(), "onnxruntime": onnxruntime.__version__,
                "cv2": cv2.__version__, "numpy": numpy.__version__}
    clips = make_clips()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    first = conditions()
    if first["power_plugged"] is not True:
        print(f"BLOCKED: not on AC power ({first})")
        return 2
    rows = []
    proc = psutil.Process()
    for profile in PROFILES:
        for clip_name, clip in clips.items():
            cond = first if not rows else conditions()
            settings = Settings.load(ROOT / "configs" / f"{profile}.yaml", overrides=OVERRIDES, root=ROOT)
            run_dir = ROOT / "runs" / f"{stamp}-iro-companion" / f"{profile}-{clip_name}"
            run_dir.mkdir(parents=True, exist_ok=True)
            pipe = EmotionPipeline(settings, source=str(clip), run_dir=run_dir)
            c0 = proc.cpu_times(); t0 = time.perf_counter()
            summary = pipe.run()
            wall = time.perf_counter() - t0; c1 = proc.cpu_times()
            cpu = (c1.user + c1.system) - (c0.user + c0.system)
            frames = summary.get("frames", 0); dropped = summary.get("dropped_frames", 0)
            cam = frames + dropped
            pm = summary.get("person_ms")
            row = {"profile": profile, "clip": clip_name, "frames": frames, "dropped": dropped,
                   "camera_frames": cam, "cpu_s": round(cpu, 2), "wall_s": round(wall, 2),
                   "cpu_pct_of_core": round(cpu / wall * 100, 1),
                   "cpu_ms_per_camera_frame": round(cpu / cam * 1000, 2) if cam else None,
                   "person_calls": summary.get("person_calls"),
                   "person_ms_p50": pm.get("p50") if pm else None,
                   "conditions_before": cond}
            rows.append(row)
            print(f"done {profile} {clip_name}: {row['cpu_pct_of_core']}% dropped {dropped}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"versions": versions, "power_plan": plan, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print("| Profile | Clip | Frames | Dropped | Camera frames | CPU s | Wall s | CPU % of a core | CPU ms/camera frame | Person calls | Person p50 ms | AC/charge | Other load % | RAM free GB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        c = r["conditions_before"]
        print(f"| {r['profile']} | {r['clip']} | {r['frames']} | {r['dropped']} | {r['camera_frames']} | {r['cpu_s']} | "
              f"{r['wall_s']} | {r['cpu_pct_of_core']} | {r['cpu_ms_per_camera_frame']} | {r['person_calls']} | "
              f"{r['person_ms_p50']} | {'AC' if c['power_plugged'] else 'battery'} {c['battery_percent']}% | "
              f"{c['other_cpu_percent_3s']} | {c['ram_available_gb']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
