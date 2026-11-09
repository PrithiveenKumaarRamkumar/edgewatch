"""Benchmark Laya's scene choices on the output of each emotion model, on identical frames.

  python -m iro laya-bench --video clip.mp4                    # both models (default --emotion both)
  python -m iro laya-bench --video clip.mp4 --emotion fer      # one of them
  python -m iro laya-bench --states deepface=runs/.../emotion/states.jsonl --states fer=...   # no re-run

1. edgewatch (decider.edgewatch_dir, branch local-cpu-emotion-fer, which carries both configs) plays
   the clip through each model with every frame processed, saving what GET /state would serve every
   --every seconds (emotion bench --states):
     deepface  configs/emotion.yaml       YuNet + deepface's FER-2013 model, 7 emotions
     fer       configs/emotion_fer.yaml   MediaPipe BlazeFace + FER-Plus, 8 emotions
2. Each states file is replayed on the clip's clock through the code IRO runs: Perception.ingest ->
   Decider (situations, menus, the never rule, the confidence gate) -> Body (the arbiter, sim
   backend). Laya answers for real, and its measured time (x --latency-scale, for a slower CPU)
   passes on the clip's clock before the answer is acted on, so the stale guard sees what IRO would.
3. The report compares, per model: how spread its emotion scores are (top probability, entropy:
   what Laya reads beyond the top word), the situations it produced, Laya's choices and confidence,
   what was played, waited or dropped, and Laya's time.

Without labels this measures differences, not accuracy: act the emotions on purpose and note when.
"""
from __future__ import annotations

import copy
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from .backend.sim import SimBackend
from .body import Body
from .decider import Decider, LayaProcess, edgewatch_python, spread
from .perception import Perception

EMOTION_CONFIGS = {"deepface": "configs/emotion.yaml", "fer": "configs/emotion_fer.yaml"}


class ReplayClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def models_for(choice: str) -> list[str]:
    return list(EMOTION_CONFIGS) if choice == "both" else [choice]


def run_edgewatch(cfg: dict, video: Path, models: list[str], out_dir: Path, every_s: float) -> dict[str, Path]:
    """edgewatch emotion bench --states on the clip; returns {model: states.jsonl}."""
    d = cfg["decider"]
    ew = Path(str(d["edgewatch_dir"])).expanduser()
    python = edgewatch_python(d)
    configs = [EMOTION_CONFIGS[m] for m in models]
    missing = [c for c in configs if not (ew / c).is_file()]
    if missing:
        raise SystemExit(f"{ew} has no {', '.join(missing)}: check out edgewatch's local-cpu-emotion-fer branch")
    ew_out = out_dir / "edgewatch"
    cmd = [str(python), "-m", "edgewatch", "emotion", "bench", "--source", str(video.resolve()),
           "--configs", *configs, "--states", str(every_s), "--out", str(ew_out.resolve())]
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ew, check=True)
    return {m: ew_out / Path(EMOTION_CONFIGS[m]).stem / "states.jsonl" for m in models}


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def replay(states: Path, cfg: dict, laya, latency_scale: float = 1.0, log: Path | None = None) -> dict:
    """Replay one states.jsonl through Perception -> Decider -> Body on the clip's clock."""
    cfg = copy.deepcopy(cfg)
    d = cfg["decider"]
    d["enabled"], d["log"] = True, str(log) if log else ""
    cfg["perception"]["stale_after_s"] = 1e9  # a replay has no live clock to fall behind
    cfg["perception"]["url"] = f"replay of {states.name}"
    clock = ReplayClock()
    body = Body(SimBackend(echo=False), cfg, clock)
    perception = Perception(cfg, clock=clock)
    decider = Decider(body, cfg, laya=laya, clock=clock, background=False)
    decider.started = True  # the caller has loaded Laya once for every model
    rows = [json.loads(line) for line in states.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{states}: no states")
    busy_until, inflight, queued = -1.0, None, None
    decisions, ms_all = [], []
    emo_s, tops, ents, prev_t, face_ids = Counter(), [], [], None, set()
    classifier = rows[0].get("classifier")

    def ask(sit, start):
        answer, ms, error = decider.ask(sit)
        ms_all.append(ms)
        return (start + ms / 1000 * latency_scale, sit, answer, ms, error)

    for st in rows:
        t = float(st.get("t") or 0.0)
        clock.t = t
        new = perception.ingest(st)
        faces = perception.faces()
        decider.latest_faces = faces
        dt = 0.0 if prev_t is None else max(0.0, t - prev_t)
        prev_t = t
        if faces:
            face_ids.update(f["id"] for f in faces)
            p = faces[0]
            if p.get("emotion"):
                emo_s[p["emotion"]] += dt
            sp = spread(p.get("emotions"))
            if sp:
                tops.append(sp[0])
                ents.append(sp[1])
        while inflight is not None and inflight[0] <= t:  # Laya's answer arrives
            _, sit, answer, ms, error = inflight
            decisions.append(decider.act(sit, answer, ms, error, faces))
            busy_until, inflight = inflight[0], None
            if queued is not None:
                inflight, queued = ask(queued, busy_until), None
        sit = decider.read(faces, new, t)
        if sit is not None:
            if inflight is None:
                inflight = ask(sit, t)
            else:
                queued = sit  # one waiting at most, as in the service
    while inflight is not None:  # answers due after the clip's last frame, against its last picture
        clock.t = max(clock.t, inflight[0])
        _, sit, answer, ms, error = inflight
        decisions.append(decider.act(sit, answer, ms, error, decider.latest_faces))
        busy_until, inflight = inflight[0], None
        if queued is not None:
            inflight, queued = ask(queued, busy_until), None
    for r in decisions:
        r.pop("ago_t", None)
    duration = float(rows[-1].get("t") or 0.0) - float(rows[0].get("t") or 0.0)
    confs = [float(r["confidence"]) for r in decisions if r.get("confidence") is not None]
    return {
        "states": str(states), "classifier": classifier, "detector": rows[0].get("detector"),
        "seconds": round(duration, 1), "snapshots": len(rows), "faces": len(face_ids),
        "seconds_by_emotion": {k: round(v, 1) for k, v in emo_s.most_common()},
        "mean_top_probability": round(sum(tops) / len(tops), 3) if tops else None,
        "mean_entropy": round(sum(ents) / len(ents), 3) if ents else None,
        "situations": dict(Counter(r["situation"] for r in decisions)),
        "outcomes": dict(Counter(r["outcome"] for r in decisions)),
        "played": dict(Counter(r["scene"] for r in decisions if r["outcome"] == "played")),
        "played_by_laya": sum(r["outcome"] == "played" and r["by"] == "laya" for r in decisions),
        "played_by_table": sum(r["outcome"] == "played" and r["by"] == "table" for r in decisions),
        "laya_ms_p50": _pct(ms_all, 0.5), "laya_ms_p95": _pct(ms_all, 0.95),
        "mean_confidence": round(sum(confs) / len(confs), 3) if confs else None,
        "decisions": decisions,
    }


def render(report: dict) -> str:
    res = report["results"]
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"# Laya decisions on each emotion model ({report.get('video') or 'replayed states'})", "",
             f"Laya {report.get('laya') or '?'}; latency scale {report['latency_scale']}; "
             f"decider menus and rules from the config ({report.get('config') or 'defaults'}).", "",
             "| model | emotion model | seconds | faces | mean top probability | mean entropy | situations | "
             "played (Laya + table) / waited / dropped | scenes played | Laya ms p50 / p95 | mean confidence |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        o = r["outcomes"]
        lines.append(f"| {name} | {r['classifier']} | {r['seconds']} | {r['faces']} | {f(r['mean_top_probability'])} | "
                     f"{f(r['mean_entropy'])} | {', '.join(f'{k} {v}' for k, v in r['situations'].items()) or '-'} | "
                     f"{o.get('played', 0)} ({r['played_by_laya']} + {r['played_by_table']}) / {o.get('waited', 0)} / "
                     f"{o.get('dropped', 0) + o.get('refused', 0)} | "
                     f"{', '.join(f'{k} {v}' for k, v in r['played'].items()) or '-'} | "
                     f"{f(r['laya_ms_p50'], 0)} / {f(r['laya_ms_p95'], 0)} | {f(r['mean_confidence'])} |")
    lines += ["", "Entropy is 0 when the model puts everything on one emotion and 1 when it spreads evenly: "
              "the higher it is, the more Laya reads beyond the top word.", ""]
    for name, r in res.items():
        lines += [f"## {name}: every decision", "",
                  "| t (s) | situation | emotion scores read | Laya's top 3 | scene | by | outcome | why |",
                  "|---|---|---|---|---|---|---|---|"]
        for x in r["decisions"]:
            top3 = ", ".join(f"{k} {v:.0%}" for k, v in sorted((x.get("probabilities") or {}).items(),
                                                               key=lambda kv: -kv[1])[:3])
            scores = x["state"].split("Emotion scores: ")[-1].rstrip(".") if "Emotion scores: " in x["state"] else "-"
            lines.append(f"| {x['t']:.1f} | {x['situation']} | {scores} | {top3 or '-'} | {x.get('scene') or '-'} | "
                         f"{x.get('by') or '-'} | {x['outcome']} | {x.get('why') or ''} |")
        if not r["decisions"]:
            lines.append("| | no situation | | | | | | |")
        lines.append("")
    lines.append("Agreement is not accuracy: act the emotions on purpose and note when, to score them.")
    return "\n".join(lines) + "\n"


def run(cfg: dict, video: str | None, emotion: str, states: list[str], every_s: float, latency_scale: float,
        out: str | None, laya=None, config_path: str | None = None) -> dict:
    out_dir = Path(out) if out else Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-laya-bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    if states:
        paths = {}
        for item in states:
            name, sep, path = item.partition("=")
            if not sep:
                raise SystemExit(f"--states {item!r}: use MODEL=PATH, e.g. fer=runs/x/edgewatch/emotion_fer/states.jsonl")
            paths[name] = Path(path)
    elif video:
        paths = run_edgewatch(cfg, Path(video), models_for(emotion), out_dir, every_s)
    else:
        raise SystemExit("laya-bench needs --video CLIP (record one: python -m edgewatch emotion record) or --states")
    own = laya is None
    if own:
        laya = LayaProcess(cfg)
        print(f"loading Laya from {laya.model_dir} ...", flush=True)
        if not laya.start():
            raise SystemExit(f"Laya did not start: {laya.error}")
    try:
        results = {}
        for name, path in paths.items():
            print(f"replaying {name}: {path}", flush=True)
            results[name] = replay(path, cfg, laya, latency_scale, log=out_dir / f"decisions-{name}.jsonl")
    finally:
        if own:
            laya.close()
    report = {"video": video, "laya": getattr(laya, "model", None), "latency_scale": latency_scale,
              "config": config_path, "results": results}
    (out_dir / "laya-bench.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(render(report), encoding="utf-8")
    print(f"\n{render(report)}\nreport: {out_dir / 'report.md'}", flush=True)
    return report
