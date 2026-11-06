"""VLM benchmark: efficiency (cold load, TTFT, decode rate, peak RSS) and direct-answer quality.

For each model x image size: start its server once, time the first request separately (cold),
then run every sample `repeats` times with prompt caching off. Narrations are stored for the
decision-layer benchmark; direct answers (JSON-schema constrained where the backend supports it)
are stored for the "VLM decides by itself" arm.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..util import JsonlWriter
from ..vlm import open_vlm
from ..vlm.images import fmt_times, pack_keyframes
from . import write_manifest
from .dataset import filter_tags, load_samples
from .sysmon import Sampler


def direct_schema(questions: dict, with_description: bool = False) -> dict:
    props = {"description": {"type": "string"}} if with_description else {}
    for qid, q in questions.items():
        if q["type"] == "noul":
            props[qid] = {"type": "boolean"}
        elif q["type"] == "choice":
            props[qid] = {"type": "string", "enum": list(q["criteria"])}
        else:
            props[qid] = {"type": "integer", "minimum": 0, "maximum": len(q["criteria"]) - 1}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def direct_prompt_compact(questions: dict, header: str, with_description: bool = False) -> str:
    """~120 tokens instead of ~400: one JSON template line plus each field's meaning in a few words.
    Prefill dominates on a CPU, so this roughly halves the time to the first token of a direct answer."""
    parts = ['"description": "<under 20 words>"'] if with_description else []
    meaning = []
    for qid, q in questions.items():
        if q["type"] == "noul":
            parts.append(f'"{qid}": true|false')
            meaning.append(f"{qid} = {q['instructions'].rstrip('.')}")
        elif q["type"] == "choice":
            parts.append(f'"{qid}": ' + "|".join(f'"{k}"' for k in q["criteria"]))
        else:
            parts.append(f'"{qid}": 0-{len(q["criteria"]) - 1} ({", ".join(f"{i} {v}" for i, v in enumerate(q["criteria"]))})')
    return f"{header}\nReply with JSON only: {{{', '.join(parts)}}}\nWhere: " + "; ".join(meaning) + "."


def direct_prompt(questions: dict, header: str, with_description: bool = False) -> str:
    """The description goes last: small models overrun any word limit, and a cut-off description
    then costs only the description, not the answers."""
    lines = [header, "Fields:"]
    for qid, q in questions.items():
        if q["type"] == "noul":
            lines.append(f'- "{qid}" (true or false): {q["instructions"]}')
        elif q["type"] == "choice":
            opts = "; ".join(f"{k} = {v}" for k, v in q["criteria"].items())
            lines.append(f'- "{qid}" (one of {", ".join(q["criteria"])}): {q["instructions"]} ({opts})')
        else:
            lv = "; ".join(f"{i} = {v}" for i, v in enumerate(q["criteria"]))
            lines.append(f'- "{qid}" (integer 0-{len(q["criteria"]) - 1}): {q["instructions"]} ({lv})')
    if with_description:
        lines.append('- "description" (string, at most 15 words): the person in the latest frame: posture and '
                     "whether they are on the floor")
    lines.append("Reply with a single JSON object with exactly these fields.")
    return "\n".join(lines)


def parse_direct(text: str, questions: dict) -> tuple[dict, bool]:
    """Lenient: the first {...} block; booleans/options/levels coerced. Returns (answers, parsed_ok)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        obj = {}
    answers = {}
    for qid, q in questions.items():
        v = obj.get(qid)
        if v is None:
            continue
        if q["type"] == "noul":
            if isinstance(v, str):
                v = v.strip().lower() in ("true", "yes", "1")
            answers[qid] = {"type": "noul", "prediction": bool(v), "p_yes": 1.0 if v else 0.0}
        elif q["type"] == "choice":
            s = str(v).strip().lower()
            opt = next((k for k in q["criteria"] if k.lower() == s), None)
            if opt is None:  # "lying down" -> lying, but only when exactly one option is named
                hits = [k for k in q["criteria"] if re.search(rf"\b{re.escape(k.lower())}\b", s)]
                opt = hits[0] if len(hits) == 1 else None
            if opt:
                answers[qid] = {"type": "choice", "prediction": opt, "probabilities": {opt: 1.0}}
        else:
            try:
                lv = max(0, min(len(q["criteria"]) - 1, int(round(float(v)))))
                answers[qid] = {"type": "score", "prediction": lv, "probabilities": {str(lv): 1.0}}
            except (TypeError, ValueError):
                pass
    return answers, bool(obj)


def _file_mb(spec, settings) -> float | None:
    from ..models import vlm_disk_mb

    return vlm_disk_mb(spec, settings)


def run(settings, bench_cfg: dict, out_dir: Path, models: list[str] | None = None, limit: int | None = None) -> Path:
    cfg = bench_cfg.get("vlm", {})
    samples = filter_tags(load_samples(settings.path(bench_cfg["dataset"])), bench_cfg.get("sample_tags"))
    samples = samples[:limit] if limit else samples
    questions = settings.questions["questions"]
    prompts = settings.questions.get("prompts", {})
    # direct_prompt: compact + direct_description: true is exactly the local pipeline's fallback call
    with_desc = bool(cfg.get("direct_description", False))
    build_direct = direct_prompt_compact if cfg.get("direct_prompt", "full") == "compact" else direct_prompt
    direct_max = int(cfg.get("direct_max_tokens", 160))
    schema = direct_schema(questions, with_desc)
    write_manifest(out_dir, "vlm", settings, bench_cfg, {"dataset": str(settings.path(bench_cfg["dataset"])),
                                                        "n_samples": len(samples)})
    results = JsonlWriter(out_dir / "vlm_results.jsonl")
    model_rows = JsonlWriter(out_dir / "vlm_models.jsonl")
    sides = cfg.get("image_max_side", [512])
    sides = sides if isinstance(sides, list) else [sides]
    repeats, warmup = int(cfg.get("repeats", 3)), int(cfg.get("warmup", 1))
    max_tokens, temp = int(cfg.get("max_tokens", 96)), float(cfg.get("temperature", 0.1))
    for name in models or cfg.get("models", []):
        spec = settings.vlm_spec(name)
        for side in sides:
            tag = f"{name}@{side}"
            print(f"\n=== {tag} ({spec.get('backend', 'llamacpp')}, {spec.get('quant')}) ===", flush=True)
            sampler = None
            try:
                handle = open_vlm(spec, settings, threads=cfg.get("threads"), log_dir=out_dir,
                                  cache_prompt=cfg.get("cache_prompt", False), stream=True)
            except Exception as e:
                print(f"  skipped: {e}")
                model_rows.write({"model": name, "image_side": side, "error": str(e)})
                continue
            try:
                sampler = Sampler(handle.pid, cfg.get("sample_interval_s", 0.2)).start()
                base = {"model": name, "family": spec.get("family"), "params": spec.get("params"),
                        "quant": spec.get("quant"), "backend": spec.get("backend", "llamacpp"), "image_side": side}
                first = True
                for rep in range(warmup + repeats):
                    for s in samples:
                        imgs = pack_keyframes(s.jpegs(), s.times, int(spec.get("max_images", 1)),
                                              cfg.get("multi_image", "auto"), side)
                        times = fmt_times(s.times)
                        res = handle.client.chat(imgs, prompts.get("narrate", "Describe the frames.").format(times=times),
                                                 max_tokens=max_tokens, temperature=temp)
                        kind = "cold" if first else ("warmup" if rep < warmup else "narrate")
                        first = False
                        results.write({**base, "kind": kind, "rep": rep - warmup, "sample_id": s.id,
                                       "n_frames": len(s.images), **res.to_dict()})
                        if res.error:
                            print(f"  {s.id}: ERROR {res.error}")
                        elif kind == "narrate" and rep == warmup:
                            print(f"  {s.id}: {res.total_ms / 1e3:6.1f}s ttft {(res.ttft_ms or 0) / 1e3:5.1f}s "
                                  f"{res.gen_tok_s or 0:5.1f} tok/s | {res.text[:90]!r}", flush=True)
                        if cfg.get("direct_answers", True) and rep >= warmup:
                            dprompt = build_direct(questions, prompts.get("direct", "").format(times=times), with_desc)
                            dres = handle.client.chat(imgs, dprompt, system=prompts.get("direct_system"),
                                                      max_tokens=direct_max, temperature=0.0, json_schema=schema)
                            answers, ok = parse_direct(dres.text, questions)
                            results.write({**base, "kind": "direct", "rep": rep - warmup, "sample_id": s.id,
                                           "answers": answers, "parsed": ok, **dres.to_dict()})
            finally:
                stats = sampler.stop() if sampler else {}
                model_rows.write({"model": name, "image_side": side, "family": spec.get("family"), "quant": spec.get("quant"),
                                  "backend": spec.get("backend", "llamacpp"), "load_s": handle.load_s,
                                  "files_mb": _file_mb(spec, settings), **stats})
                handle.close()
    results.close()
    model_rows.close()
    return out_dir
