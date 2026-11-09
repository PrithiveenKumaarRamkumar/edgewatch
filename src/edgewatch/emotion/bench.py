"""Compare emotion flavours on the same footage.

  python -m edgewatch emotion record --source 0 --seconds 60 --out data/emotion/me.mp4
  python -m edgewatch emotion bench --source data/emotion/me.mp4 --configs configs/emotion.yaml configs/emotion_fer.yaml

record saves webcam frames to a video (local only; data/ is git-ignored). bench plays that file through
each config's whole pipeline with every frame processed (no real-time skipping), so both see identical
frames, and reports speed, how often a face was found, and how often the flavours agree second by
second. Agreement is not accuracy: label the clip (say which emotion you acted when) to score them.

--states also saves, per config, what GET /state would have served every `states_every_s` of clip
time (states.jsonl: faces with boxes and every emotion's probability, the events, the picture size).
Consumers that poll /state live, such as IRO's decider (iro-autonomy: python -m iro laya-bench),
replay those files to compare the flavours on identical frames.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path


def record(settings, source, seconds: float, out: Path) -> Path:
    import cv2

    from ..camera import open_camera

    cam = open_camera(settings.pipeline.get("camera", {}), source)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, n, t0 = None, 0, time.perf_counter()
    try:
        while time.perf_counter() - t0 < seconds:
            f = cam.read()
            if f is None:
                break
            if writer is None:
                h, w = f.image.shape[:2]
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(getattr(cam, "fps", 30) or 30), (w, h))
            writer.write(f.image)
            n += 1
    finally:
        cam.close()
        if writer is not None:
            writer.release()
    el = time.perf_counter() - t0
    print(f"{out}: {n} frames in {el:.1f} s ({n / max(el, 1e-9):.1f} fps)")
    return out


STATE_SKIP = ("timeline", "prompts", "structure", "settings")  # not needed to replay /state


def record_states(p, path: Path, every_s: float):
    """Wrap p.step so the /state snapshot is appended to path every every_s of clip time."""
    f = open(path, "w", encoding="utf-8")
    step, last = p.step, [-1e9]

    def stepped(img, frame_t):
        events = step(img, frame_t)
        if p.now_t - last[0] >= every_s - 1e-6:  # frame times are floats
            last[0] = p.now_t
            st = {k: v for k, v in p.state().items() if k not in STATE_SKIP}
            h, w = img.shape[:2]
            st["frame_size"] = [w, h]
            f.write(json.dumps(st, default=str) + "\n")
        return events

    p.step = stepped
    return f


def bench(config_paths: list[str], source: Path, root: Path, out_dir: Path, states_every_s: float | None = None) -> dict:
    from ..config import Settings
    from .pipeline import EmotionPipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for cfg in config_paths:
        s = Settings.load(cfg, root=root)
        s.pipeline.setdefault("camera", {})["realtime_files"] = False   # every frame, as fast as possible
        e = s.pipeline.setdefault("emotion", {})
        e["timeline_s"] = 24 * 3600                                       # keep the whole clip's timeline
        e.setdefault("describe", {})["vlm"] = "none"
        name = Path(cfg).stem
        p = EmotionPipeline(s, source=str(source), run_dir=out_dir / name)
        states = record_states(p, out_dir / name / "states.jsonl", states_every_s) if states_every_s else None
        t0 = time.perf_counter()
        try:
            summary = p.run()
        finally:
            if states:
                states.close()
        wall = time.perf_counter() - t0
        per_s = {int(t): emo for t, _, emo, _ in p.timeline}
        shares = Counter(v for v in per_s.values() if v)
        results.append({
            "config": cfg, "detector": summary["detector"], "classifier": summary["classifier"],
            "frames": summary["frames"], "frames_with_face": p.frames_with_face, "faces_seen": summary["faces_seen"],
            "detector_ms": summary["detector_ms"], "emotion_ms": summary["emotion_ms"],
            "fps": round(summary["frames"] / max(wall, 1e-9), 1), "events": summary["events"],
            "seconds_by_emotion": dict(shares.most_common()), "per_second": per_s,
            "states": str(out_dir / name / "states.jsonl") if states else None})
        print(f"{name}: {summary['frames']} frames in {wall:.1f} s", flush=True)
    agree = None
    if len(results) >= 2:
        a, b = results[0]["per_second"], results[1]["per_second"]
        both = [k for k in a if a[k] and b.get(k)]
        agree = {"seconds_both_read": len(both), "same_emotion": sum(a[k] == b[k] for k in both)}
    report = {"source": str(source), "results": results, "agreement_first_two": agree}
    (out_dir / "bench.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(render(report), encoding="utf-8")
    return report


def render(r: dict) -> str:
    f = lambda v, d=1: "-" if v is None or v != v else f"{v:.{d}f}"  # noqa: E731
    lines = [f"# Emotion flavours on {Path(r['source']).name}", "",
             "| config | detector | model | frames | frames with a face | faces seen | detector ms p50 / p95 | "
             "emotion ms p50 | fps (every frame) | emotion changes | check-ins | seconds by emotion |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["results"]:
        d, m, ev = x["detector_ms"], x["emotion_ms"], x["events"]
        share = ", ".join(f"{k} {v}" for k, v in x["seconds_by_emotion"].items())
        lines.append(f"| {Path(x['config']).name} | {x['detector']} | {x['classifier']} | {x['frames']} | "
                     f"{x['frames_with_face']} ({100 * x['frames_with_face'] / max(1, x['frames']):.0f}%) | {x['faces_seen']} | "
                     f"{f(d['p50'])} / {f(d['p95'])} | {f(m['p50'], 2)} | {x['fps']} | {ev.get('emotion_change', 0)} | "
                     f"{ev.get('checkin', 0)} | {share} |")
    a = r.get("agreement_first_two")
    if a:
        lines += ["", f"The first two agree on {a['same_emotion']} of {a['seconds_both_read']} seconds where both read a "
                      "face. Agreement is not accuracy: label the clip to score them."]
    return "\n".join(lines) + "\n"
