"""Whole pipelines (a face detector and an emotion model through EmotionPipeline) on a 640x480 clip with the
settings IRO's camera service uses, with an optional YOLOv8n person check twice a second."""
from __future__ import annotations

import time
from pathlib import Path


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


def run_pipeline(config, clip, root: Path, out_dir: Path, max_side: int | None = 320, person=None,
                 person_every_s: float = 0.5) -> dict:
    """max_side None: a fixed-input detector (UltraFace, YOLO-face) at its native size, IRO's settings unchanged."""
    overrides = [*IRO_SETTINGS, *([f"emotion.detect_max_side={max_side}"] if max_side is not None else []),
                 "camera.realtime_files=false", "emotion.describe.vlm=none"]
    s = Settings.load(config, overrides=overrides, root=root)
    s.pipeline["emotion"]["timeline_s"] = 24 * 3600
    out_dir.mkdir(parents=True, exist_ok=True)
    p = EmotionPipeline(s, source=str(clip), run_dir=out_dir)       # no HTTP API is started by run()
    person_ms: list[float] = []
    if person is not None:
        _with_person_check(p, OrtDetector(person, threads=2), person_every_s, person_ms)
    sampler = Sampler(interval_s=1.0, children=False).start()   # the pipeline's own process, lightly: no tree walk
    t0 = time.perf_counter()
    try:
        with LoopConditions() as around:        # power, CPU (this process and the rest) and frequency around the run
            summary = p.run()
    finally:
        wall = time.perf_counter() - t0
        sys = sampler.stop()
    n = summary["frames"]
    return {"config": str(config), "clip": str(clip), "max_side": max_side,
            "person": str(person) if person is not None else None,
            "frames": n, "wall_s": round(wall, 2), "fps": round(n / max(wall, 1e-9), 2),
            "ms_per_frame": round(wall * 1000.0 / max(n, 1), 2),
            "detector_ms": summary["detector_ms"], "emotion_ms": summary["emotion_ms"],
            "person_ms": person_ms, "cpu_pct_mean": sys["cpu_mean_pct"], "rss_peak_mb": sys["rss_peak_mb"],
            "loop": around.result}
