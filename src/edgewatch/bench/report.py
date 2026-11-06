"""Turn a run directory into report.md (and CSVs): efficiency and quality tables per benchmark."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from ..config import Settings
from ..util import read_jsonl, summarize
from .dataset import load_samples
from .metrics import aggregate, score_answers


def _f(x, nd=1, unit="") -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x:.{nd}f}{unit}"


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _csv(path: Path, headers: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def _labels(manifest: dict, settings: Settings) -> dict:
    ds = manifest.get("dataset") or (manifest.get("bench") or {}).get("dataset")
    try:
        return {s.id: s.labels for s in load_samples(settings.path(ds))}
    except Exception:
        return {}


def vlm_section(run: Path, settings: Settings, manifest: dict) -> list[str]:
    rows = read_jsonl(run / "vlm_results.jsonl")
    models = {(m["model"], m.get("image_side")): m for m in read_jsonl(run / "vlm_models.jsonl")} \
        if (run / "vlm_models.jsonl").exists() else {}
    labels = _labels(manifest, settings)
    questions = settings.questions["questions"]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["model"], r.get("image_side"))][r["kind"]].append(r)
    eff, qual = [], []
    for key in sorted(by, key=lambda k: (str(k[0]), k[1] or 0)):
        g = by[key]
        m = models.get(key, {})
        n = [r for r in g["narrate"] if not r.get("error")]
        cold = (g["cold"] or [{}])[0]
        eff.append([key[0], key[1], m.get("quant") or (n[0]["quant"] if n else ""), m.get("backend", ""),
                    _f(m.get("files_mb"), 0), _f(m.get("load_s"), 1), _f(m.get("rss_peak_mb"), 0),
                    _f((cold.get("total_ms") or 0) / 1e3 if cold else None, 1),
                    _f(summarize([r.get("ttft_ms") for r in n])["p50"] / 1e3, 2),
                    _f(summarize([r["total_ms"] for r in n])["p50"] / 1e3, 2),
                    _f(summarize([r["total_ms"] for r in n])["p95"] / 1e3, 2),
                    _f(summarize([r.get("gen_tok_s") for r in n])["p50"], 1),
                    _f(summarize([r.get("prompt_tokens") for r in n])["p50"], 0),
                    _f(m.get("temp_max_c"), 0), m.get("throttled") or "–",
                    sum(1 for r in g["narrate"] if r.get("error"))])
        d = [r for r in g["direct"] if r["sample_id"] in labels]
        if d:
            scored = [x for r in d for x in score_answers(labels[r["sample_id"]], r.get("answers"), questions)]
            agg = aggregate(scored)
            qual.append([key[0], key[1], _f(100 * sum(1 for r in d if r.get("parsed")) / len(d), 0, "%"),
                         *(_f(agg.get(q, {}).get("accuracy"), 2) for q in questions),
                         _f(agg.get("_all", {}).get("brier"), 3)])
    h_eff = ["model", "img", "quant", "backend", "files MB", "load s", "peak RSS MB", "cold s", "TTFT p50 s",
             "total p50 s", "total p95 s", "decode tok/s", "prompt tok", "max °C", "throttled", "errors"]
    out = ["## VLM efficiency", "", _table(h_eff, eff), ""]
    _csv(run / "vlm_efficiency.csv", h_eff, eff)
    if qual:
        h_q = ["model", "img", "JSON ok", *questions, "mean Brier"]
        out += ["## VLM answering directly (no OpenJev): accuracy per question", "", _table(h_q, qual), "",
                "Direct answers have no probabilities, so Brier treats them as certain. A labelled question left "
                "unanswered (unparseable JSON or a missing field) counts as wrong.", ""]
        _csv(run / "vlm_direct_quality.csv", h_q, qual)
    return out


def openjev_section(run: Path, settings: Settings, manifest: dict) -> list[str]:
    rows = [r for r in read_jsonl(run / "openjev_results.jsonl") if "sample_id" in r]
    vlm_run = Path(manifest.get("vlm_run") or "__none__")
    vman = json.loads((vlm_run / "manifest.json").read_text()) if (vlm_run / "manifest.json").exists() else manifest
    labels = _labels(vman, settings)
    questions = settings.questions["questions"]
    by = defaultdict(list)
    for r in rows:
        by[(r["endpoint"], r["vlm_model"], r.get("image_side"), r["state_mode"])].append(r)
    table = []
    for key in sorted(by, key=str):
        rs = [r for r in by[key] if not r.get("error") and r["sample_id"] in labels]
        scored = [x for r in rs for x in score_answers(labels[r["sample_id"]], r.get("answers"), questions)]
        agg = aggregate(scored)
        table.append([*key[:2], key[2] or "–", key[3], rs[0].get("jev_model", "") if rs else "",
                      *(_f(agg.get(q, {}).get("accuracy"), 2) for q in questions),
                      _f(agg.get("_all", {}).get("brier"), 3), _f(agg.get("fell", {}).get("ece"), 3),
                      _f(summarize([r.get("latency_ms") for r in rs])["p50"], 0),
                      _f(summarize([r.get("input_tokens") for r in rs])["p50"], 0),
                      sum(1 for r in by[key] if r.get("error"))])
    h = ["endpoint", "vlm", "img", "state", "model", *questions, "mean Brier", "ECE fell", "latency p50 ms",
         "input tok", "errors"]
    _csv(run / "decision_quality.csv", h, table)
    return ["## Decision layer: accuracy per question", "", _table(h, table), "",
            "Brier: lower is better (0 = perfect, calibrated confidence matters). ECE: calibration error of P(fell).", ""]


def detector_section(run: Path) -> list[str]:
    rows = read_jsonl(run / "detector_results.jsonl")
    t = []
    for r in rows:
        if r.get("error"):
            t.append([r["config"], "skipped: " + r["error"][:60], *["–"] * 7])
            continue
        t.append([r["config"], r.get("arch") or "", _f(r.get("fps")), _f(r["infer_ms"]["p50"], 2), _f(r["infer_ms"]["p95"], 2),
                  _f(r["pre_ms"]["p50"], 2), _f(r["post_ms"]["p50"], 2),
                  _f(r.get("presence_accuracy"), 3) if r.get("presence_accuracy") is not None else "–", _f(r.get("cpu_mean_pct"), 0)])
    h = ["config", "device", "FPS", "infer p50 ms", "infer p95 ms", "pre p50 ms", "post p50 ms", "presence acc", "CPU %"]
    _csv(run / "detector.csv", h, t)
    return ["## Detector", "", _table(h, t), ""]


def replay_section(run: Path) -> list[str]:
    rows = read_jsonl(run / "replay_results.jsonl")
    t = [[r["vlm"], r["clip"], r.get("expect_incident"), " ".join(r.get("statuses") or []) or "none",
          r.get("correct", "–"), _f(r.get("descent_duration_s"), 2), _f(r.get("truth_descent_s"), 2),
          _f(r.get("time_to_suspect_s"), 1), _f(r.get("time_to_confirm_s"), 1),
          _f(r.get("vlm_ms", {}).get("p50", float("nan")) / 1e3, 1), _f(r.get("openjev_ms", {}).get("p50"), 0),
          _f((r.get("detector_ms") or {}).get("p50"), 1), _f((r.get("detector_ms_during_vlm") or {}).get("p50"), 1)]
         for r in rows]
    h = ["vlm", "clip", "expect", "incidents", "correct", "descent s", "truth s", "to suspect s", "to confirm s",
         "VLM p50 s", "decision model p50 ms", "det ms", "det ms (VLM busy)"]
    _csv(run / "replay.csv", h, t)
    return ["## End-to-end replay", "", _table(h, t), "",
            "Times are relative to the labelled end of the fall (person on the floor).", ""]


def build(run_dir: str | Path, settings: Settings) -> Path:
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
    lines = [f"# edgewatch benchmark: {run.name}", "",
             f"{manifest.get('pi_model') or manifest.get('platform', '')}, Python {manifest.get('python', '')}, "
             f"{manifest.get('cpu_count', '?')} cores, {manifest.get('ram_gb', '?')} GB RAM. Created {manifest.get('created', '')}.", ""]
    if (run / "detector_results.jsonl").exists():
        lines += detector_section(run)
    if (run / "vlm_results.jsonl").exists():
        lines += vlm_section(run, settings, manifest)
    if (run / "openjev_results.jsonl").exists():
        lines += openjev_section(run, settings, manifest)
    if (run / "replay_results.jsonl").exists():
        lines += replay_section(run)
    path = run / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
