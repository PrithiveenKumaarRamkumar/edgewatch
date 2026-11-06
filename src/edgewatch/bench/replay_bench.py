"""End-to-end replay: labelled clips through the full pipeline in real time.

Per clip: did the right incidents open, how long after the labelled event (time to suspect,
time to confirm), how long each stage took, and how much the detector slowed while the VLM ran.
The VLM server is started once per model and shared by every clip.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ..config import Settings
from ..pipeline import Pipeline
from ..util import JsonlWriter, read_jsonl, summarize
from ..vlm import open_vlm
from . import write_manifest
from .dataset import load_clips


def evaluate(clip, run_dir: Path, summary: dict) -> dict:
    analyses = [r for r in read_jsonl(run_dir / "analyses.jsonl")] if (run_dir / "analyses.jsonl").exists() else []
    events = [r for r in read_jsonl(run_dir / "events.jsonl")] if (run_dir / "events.jsonl").exists() else []
    incidents = summary.get("incidents", [])
    falls = [e for e in clip.events if e.get("type") == "fall"]
    t_ref = falls[0]["t_end"] if falls else None
    confirmed = [h["t"] for i in incidents for h in i["history"] if h["to"] in ("confirmed", "escalated")]
    opened = [i["opened_t"] for i in incidents]
    row = {"clip": clip.id, "expect_incident": clip.expect_incident, "incidents": len(incidents),
           "statuses": [i["status"] + (f"/{i['resolution']}" if i.get("resolution") else "") for i in incidents],
           "confirmed": bool(confirmed), "events": [e["type"] for e in events if e["type"] not in ("person_entered", "person_left")],
           "analyses": len(analyses),
           "vlm_ms": summarize([a.get("timings_ms", {}).get("vlm") for a in analyses]),
           # the decision model's time (OpenJev or Laya), over the analyses it actually answered
           "openjev_ms": summarize([a.get("timings_ms", {}).get("openjev") for a in analyses
                                    if a.get("decision_source") in ("openjev", "laya")]),
           "event_to_decision_s": summarize([a.get("event_to_decision_s") for a in analyses]),
           "detector_ms": summary.get("detector_ms"), "detector_ms_during_vlm": summary.get("detector_ms_during_vlm")}
    descents = [e for e in events if e["type"] == "descent"]
    if descents:
        row["descent_duration_s"] = descents[0]["details"].get("duration_s")
    if t_ref is not None:
        row["time_to_suspect_s"] = min(opened) - t_ref if opened else None
        row["time_to_confirm_s"] = min(confirmed) - t_ref if confirmed else None
        row["truth_descent_s"] = falls[0]["t_end"] - falls[0]["t_start"]
    if clip.expect_incident is not None:
        row["correct"] = bool(confirmed) == bool(clip.expect_incident)
    return row


def run(settings, bench_cfg: dict, out_dir: Path) -> Path:
    cfg = bench_cfg.get("replay", {})
    clips = load_clips(settings.path(bench_cfg["clips"]))
    write_manifest(out_dir, "replay", settings, bench_cfg, {"clips": [c.id for c in clips]})
    out = JsonlWriter(out_dir / "replay_results.jsonl")
    for vlm in cfg.get("vlms", [settings.pipeline["semantic"]["vlm"]]):
        spec = None if vlm in ("none", "off") else settings.vlm_spec(vlm)
        shared = None
        pipe_cfg = copy.deepcopy(settings.pipeline)
        pipe_cfg["camera"]["realtime_files"] = bool(cfg.get("realtime", True))
        pipe_cfg["semantic"]["vlm"] = vlm
        if spec is not None and spec.get("backend", "llamacpp") != "hailo_genai":
            # loaded once and shared by every clip (a llama-server, or an in-process ONNX model);
            # Hailo models are opened per pipeline because they share the NPU with the detector
            shared = open_vlm(spec, settings, threads=pipe_cfg["semantic"].get("threads"), log_dir=out_dir)
        clip_settings = Settings(pipe_cfg, settings.models, settings.questions, settings.root)
        try:
            for clip in clips:
                run_dir = out_dir / vlm / clip.id
                print(f"\n=== {vlm} on {clip.id} ===", flush=True)
                p = Pipeline(clip_settings, source=str(clip.video), run_dir=run_dir, vlm_handle=shared)
                summary = p.run(drain_timeout_s=float(cfg.get("drain_timeout_s", 120)))
                row = {"vlm": vlm, **evaluate(clip, run_dir, summary)}
                out.write(row)
                print(f"  incidents {row['statuses']}  confirmed={row['confirmed']}  "
                      f"time_to_confirm={row.get('time_to_confirm_s')}", flush=True)
        finally:
            if shared:
                shared.close()
    out.close()
    return out_dir
