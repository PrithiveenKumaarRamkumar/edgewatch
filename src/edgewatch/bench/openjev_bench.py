"""Decision-layer benchmark: the same evidence to every typed-decision endpoint.

Inputs are the narrations of a VLM benchmark run. For each endpoint (OpenJev verdict/laya on the
CPU, OpenJev DiffusionGemma on a GPU box, d1-2B via liquid_server, or `laya: <decider>` for Laya
in-process on ONNX Runtime) and each state mode:
  vlm          the VLM narration only
  vlm+context  narration plus the sample's detector context (kinematics)
  context      detector context only, no VLM (runs without a VLM run; samples without context are skipped)
Endpoints with send_images also receive the keyframes; with image_only, they also answer from
pixels alone, which is the VLM-free arm.
"""
from __future__ import annotations

from pathlib import Path

from ..decision.evidence import build_state
from ..decision.openjev import OpenJevClient, OpenJevError
from ..util import JsonlWriter, read_jsonl
from ..vlm.images import pack_keyframes
from . import write_manifest
from .dataset import filter_tags, load_samples


def run(settings, bench_cfg: dict, out_dir: Path, vlm_run: Path | None = None) -> Path:
    cfg = bench_cfg.get("openjev", {})
    samples = {s.id: s for s in filter_tags(load_samples(settings.path(bench_cfg["dataset"])), bench_cfg.get("sample_tags"))}
    questions = settings.questions["questions"]
    scene = settings.pipeline.get("scene", "home")
    max_chars = int(settings.pipeline.get("semantic", {}).get("state_max_chars", 1200))
    modes = cfg.get("state_modes", ["vlm"])
    narr = []
    if vlm_run is not None:
        narr = [r for r in read_jsonl(Path(vlm_run) / "vlm_results.jsonl")
                if r.get("kind") == "narrate" and r.get("rep") == 0 and not r.get("error") and r["sample_id"] in samples]
    elif any(m != "context" for m in modes):
        raise ValueError("state modes other than 'context' need --vlm-run")
    write_manifest(out_dir, "openjev", settings, bench_cfg, {"vlm_run": str(vlm_run) if vlm_run else None,
                                                            "dataset": str(settings.path(bench_cfg["dataset"])),
                                                            "n_narrations": len(narr)})
    out = JsonlWriter(out_dir / "openjev_results.jsonl")
    for ep in cfg.get("endpoints", []):
        if ep.get("laya"):  # in-process Laya (models.yaml decider), no server
            from ..decision.laya import open_decider

            try:
                client = open_decider(settings, ep["laya"], threads=ep.get("threads"))
            except FileNotFoundError as e:
                print(f"endpoint {ep['name']}: {e}; skipped")
                out.write({"endpoint": ep["name"], "error": str(e)})
                continue
        else:
            client = OpenJevClient(ep["base_url"], ep.get("model", "jev-latest"), ep.get("api_key"),
                                   ep.get("timeout_s", 120), send_images=ep.get("send_images", False))
        if not client.health():
            print(f"endpoint {ep['name']} at {ep['base_url']} is not reachable; skipped")
            out.write({"endpoint": ep["name"], "error": "unreachable"})
            continue
        print(f"\n=== {ep['name']} ({', '.join(client.models())}) ===", flush=True)
        jobs = []
        for r in narr:
            s = samples[r["sample_id"]]
            for mode in (m for m in modes if m != "context"):
                ctx = s.context if "context" in mode else None
                state = build_state(scene, None, r["text"], r["model"], s.times, ctx, max_chars)
                jobs.append((r["model"], r.get("image_side"), mode, s, state))
        if "context" in modes:
            for s in samples.values():
                if s.context:
                    jobs.append(("none", None, "context", s, build_state(scene, None, None, None, s.times, s.context, max_chars)))
        if cfg.get("image_only") and ep.get("send_images"):
            for s in samples.values():
                state = build_state(scene, None, None, None, s.times, s.context, max_chars)
                jobs.append(("none", None, "image_only", s, state))
        for vlm_model, side, mode, s, state in jobs:
            images = pack_keyframes(s.jpegs(), s.times, 8, "multi", side or 512) if ep.get("send_images") else None
            row = {"endpoint": ep["name"], "vlm_model": vlm_model, "image_side": side, "state_mode": mode,
                   "sample_id": s.id, "state_chars": len(state)}
            try:
                d = client.decide(state, questions, images=images)
                row.update(jev_model=d.model, answers={k: a.to_dict() for k, a in d.answers.items()},
                           latency_ms=d.latency_ms, server_model_ms=d.server_model_ms, input_tokens=d.input_tokens)
            except OpenJevError as e:
                row["error"] = str(e)
            out.write(row)
        client.close()
        print(f"  {len(jobs)} decisions", flush=True)
    out.close()
    return out_dir
