"""Detector benchmark: latency split (pre / NPU-or-CPU / post), sustained FPS, person-presence accuracy.

Each `detector.configs` entry overrides the pipeline's detector block, so Hailo YOLOv8n vs
YOLO11n vs YOLOv6n vs the CPU float baseline run on identical frames.
"""
from __future__ import annotations

import time
from pathlib import Path

from ..camera import OpenCVSource
from ..config import deep_merge
from ..perception import make_detector
from ..util import JsonlWriter, decode_jpeg, summarize
from . import write_manifest
from .dataset import load_samples
from .sysmon import Sampler


def _frames(settings, bench_cfg: dict, max_frames: int):
    src = bench_cfg.get("detector", {}).get("source", "dataset")
    if src == "dataset":
        for s in load_samples(settings.path(bench_cfg["dataset"])):
            for p in s.images:
                yield decode_jpeg(p.read_bytes()), s.labels.get("person_present")
        return
    cam = OpenCVSource(settings.path(src) if not str(src).isdigit() else int(src), realtime=False)
    try:
        for _ in range(max_frames):
            f = cam.read()
            if f is None:
                return
            yield f.image, None
    finally:
        cam.close()


def run(settings, bench_cfg: dict, out_dir: Path) -> Path:
    cfg = bench_cfg.get("detector", {})
    max_frames, warm = int(cfg.get("max_frames", 600)), int(cfg.get("warmup_frames", 20))
    write_manifest(out_dir, "detector", settings, bench_cfg)
    out = JsonlWriter(out_dir / "detector_results.jsonl")
    frames = list(_frames(settings, bench_cfg, max_frames))
    print(f"{len(frames)} frames", flush=True)
    for override in cfg.get("configs", [{}]):
        override = dict(override)
        name = override.pop("name", None)  # optional label, e.g. to tell thread counts apart
        dcfg = deep_merge(settings.pipeline.get("detector", {}), override)
        label = name or f"{dcfg.get('backend')}:{dcfg.get('model')}"
        try:
            det = make_detector(dcfg, settings)
        except Exception as e:
            print(f"{label}: skipped ({e})")
            out.write({"config": label, "error": str(e)})
            continue
        for img, _ in frames[:warm]:
            det.detect(img)
        pre, inf, post, hits, correct, labelled = [], [], [], 0, 0, 0
        sampler = Sampler(None).start()
        t0 = time.perf_counter()
        high = float(dcfg.get("score_threshold", 0.45))
        low_only = 0
        for img, truth in frames:
            r = det.detect(img)
            pre.append(r.pre_ms)
            inf.append(r.infer_ms)
            post.append(r.post_ms)
            has = any(d.label == "person" and d.score >= high for d in r.detections)
            low_only += (not has) and any(d.label == "person" for d in r.detections)
            hits += has
            if truth is not None:
                labelled += 1
                correct += has == bool(truth)
        wall = time.perf_counter() - t0
        stats = sampler.stop()
        row = {"config": label, "backend": det.name, "model": getattr(det, "model_name", dcfg.get("model")),
               "arch": getattr(det, "arch", None), "frames": len(frames), "fps": len(frames) / wall if wall else None,
               "pre_ms": summarize(pre), "infer_ms": summarize(inf), "post_ms": summarize(post),
               "person_frames": hits, "low_score_only_frames": low_only,
               "nms_threshold_lowered": getattr(det, "nms_threshold_set", None),
               "presence_accuracy": correct / labelled if labelled else None, **stats}
        out.write(row)
        print(f"{label}: {row['fps']:.1f} fps, infer p50 {row['infer_ms']['p50']:.1f} ms, "
              f"pre {row['pre_ms']['p50']:.1f} ms", flush=True)
        det.close()
    out.close()
    return out_dir
