"""Whole pipelines (a face detector and an emotion model through EmotionPipeline) on a 640x480 clip with the
settings IRO's camera service uses, with an optional YOLOv8n person check twice a second. A run decodes the clip
as fast as the pipeline goes (throughput), or plays it in real time, as IRO's camera delivers frames."""
from __future__ import annotations

import time
from pathlib import Path

import psutil

from edgewatch.bench.sysmon import LoopConditions, Sampler
from edgewatch.config import Settings
from edgewatch.emotion.pipeline import EmotionPipeline
from edgewatch.perception.ort_detector import OrtDetector

# iro-autonomy/systemd/iro-perception.service's --set overrides (the pipeline JPEG-encodes the stream each step, so
# the stream's rate and size are part of the cost)
IRO_SETTINGS = [
    "camera.width=640", "camera.height=480", "camera.fps=30",
    "emotion.detect_max_side=320", "emotion.opencv_threads=2", "emotion.classify_fps=8",
    "incident.voice.enabled=false", "stream.fps=10", "stream.max_side=800",
]
CAMERA_FPS = next(float(o.split("=", 1)[1]) for o in IRO_SETTINGS if o.startswith("camera.fps="))


def _with_person_check(p, person, every_s: float, times: list[float]):
    """Wrap p.step so the person detector runs every `every_s` of clip time, in the same thread."""
    step, last = p.step, [-1e9]

    def stepped(img, frame_t):
        events = step(img, frame_t)
        if p.now_t - last[0] >= every_s - 1e-6:       # frame times are floats
            last[0] = p.now_t
            t0 = time.perf_counter()
            person.detect(img)
            times.append((time.perf_counter() - t0) * 1000.0)
        return events

    p.step = stepped


def _cpu_s(proc) -> float:
    t = proc.cpu_times()
    return t.user + t.system


def run_pipeline(config, clip, root: Path, out_dir: Path, max_side: int | None = 320, person=None,
                 person_every_s: float = 0.5, realtime: bool = False, opencv_threads: int | None = None,
                 min_face_px: int | None = None, person_threads: int = 2) -> dict:
    """max_side None: a fixed-input detector (UltraFace, YOLO-face) at its native size, IRO's settings unchanged.
    realtime: play the clip at IRO's camera rate (CAMERA_FPS, whatever the clip's own) and skip the frames the
    pipeline is too late for, as a live camera does, so the CPU it uses is what that camera costs; otherwise every
    frame, as fast as the pipeline runs.
    opencv_threads: OpenCV's threads (YuNet) and the ONNX Runtime face detectors' (detector_threads), instead of
    IRO's 2. min_face_px: the smallest face the pipeline keeps, instead of the config's. person_threads: the person
    detector's ONNX Runtime threads (2, as the throughput rows run it)."""
    overrides = [*IRO_SETTINGS, *([f"emotion.detect_max_side={max_side}"] if max_side is not None else []),
                 f"camera.realtime_files={'true' if realtime else 'false'}", "emotion.describe.vlm=none",
                 *(["camera.drop_late_frames=true", f"camera.file_fps={CAMERA_FPS:g}"] if realtime else []),
                 *([f"emotion.opencv_threads={opencv_threads}", f"emotion.detector_threads={opencv_threads}"]
                   if opencv_threads is not None else []),
                 *([f"emotion.min_face_px={min_face_px}"] if min_face_px is not None else [])]
    s = Settings.load(config, overrides=overrides, root=root)
    s.pipeline["emotion"]["timeline_s"] = 24 * 3600
    out_dir.mkdir(parents=True, exist_ok=True)
    p = EmotionPipeline(s, source=str(clip), run_dir=out_dir)       # no HTTP API is started by run()
    person_ms: list[float] = []
    if person is not None:
        _with_person_check(p, OrtDetector(person, threads=person_threads), person_every_s, person_ms)
    proc = psutil.Process()
    sampler = Sampler(interval_s=1.0, children=False).start()   # the pipeline's own process, lightly: no tree walk
    try:
        # power, CPU (this process and the rest), clock and throttling around the run, read outside its timing
        with LoopConditions() as around:
            cpu0, t0 = _cpu_s(proc), time.perf_counter()
            try:
                summary = p.run()
            finally:
                wall, cpu = time.perf_counter() - t0, _cpu_s(proc) - cpu0
    finally:
        sys = sampler.stop()
    n = summary["frames"]
    e = s.pipeline["emotion"]
    return {"config": str(config), "clip": str(clip), "max_side": max_side,
            "person": str(person) if person is not None else None,
            "person_threads": person_threads if person is not None else None,
            "realtime": bool(realtime), "opencv_threads": e.get("opencv_threads"), "min_face_px": e.get("min_face_px"),
            "frames": n, "dropped": summary.get("dropped_frames", 0), "wall_s": round(wall, 2),
            "fps": round(n / max(wall, 1e-9), 2), "ms_per_frame": round(wall * 1000.0 / max(n, 1), 2),
            "cpu_s": round(cpu, 3),
            "detector_ms": summary["detector_ms"], "emotion_ms": summary["emotion_ms"],
            "person_ms": person_ms, "cpu_pct_mean": sys["cpu_mean_pct"], "rss_peak_mb": sys["rss_peak_mb"],
            "loop": around.result}
