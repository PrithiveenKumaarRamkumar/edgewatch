"""Install and verify Laya for the in-process runtime (no PyTorch, no server).

  python -m edgewatch laya install [laya-en-int8]   download the checkpoint, convert it to ONNX, quantize
  python -m edgewatch laya check   [laya-en-int8]   replay Convai's reference rows through the local graph
  python -m edgewatch laya predict "state text"     the configured questions, answered once

Reference rows: litert-community/Laya-English-LiteRT ships rows captured from official laya 0.3.4
`predict` (CPU, fp32) on the current English and typed-decisions checkpoints: token ids, marker
positions, raw logits and the final answers. `check` compares all four with this machine's output.
"""
from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..models import decider_spec, hf_file, hf_tree
from .laya import QTYPES, LayaModel, build_sequence, calibrated, decode, to_internal

SOURCE_FILES = ("rl_agent_config.json", "encoder/config.json", "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json", "model.safetensors")
FIXTURES = {
    "": ("litert-community/Laya-English-LiteRT", "fixtures/gate_rows_en_s256.json"),
    "typed-decisions": ("litert-community/Laya-English-LiteRT", "typed-decisions/fixtures/gate_rows_td_s256.json"),
}


def _spec(settings, name: str) -> dict:
    spec = decider_spec(settings, name)
    if spec.get("backend") != "laya_onnx":
        raise ValueError(f"{name} is not a Laya entry (backend {spec.get('backend')})")
    return spec


def install(settings, name: str, keep_source: bool = False) -> Path:
    from .laya_onnx import export, quantize_int8

    spec = _spec(settings, name)
    out = settings.path(spec["model_dir"])
    sub = (spec.get("subfolder") or "").strip("/")
    graphs = {"fp32": out / "model.onnx", "int8": out / "model_int8.onnx"}
    want = spec.get("precision", "int8")
    if graphs[want].exists() and (out / "rl_agent_config.json").exists():
        print(f"{name}: {graphs[want]} present")
        return out
    src = out / "source"
    if not graphs["fp32"].exists():
        tree = dict(hf_tree(spec["hf_repo"]))
        files = [(f"{sub}/{p}" if sub else p) for p in SOURCE_FILES]
        missing = [f for f in files if f not in tree]
        if missing:
            raise FileNotFoundError(f"{spec['hf_repo']}: missing {missing}")
        print(f"{name} <- {spec['hf_repo']}{'/' + sub if sub else ''}: {sum(tree[f] for f in files) / 1e6:.0f} MB")
        for f, local in zip(files, SOURCE_FILES):
            hf_file(spec["hf_repo"], f, src / local, tree[f])
        t0 = time.perf_counter()
        print(f"converting to ONNX (fp32) -> {graphs['fp32']}", flush=True)
        export(src, out, quantize=False)
        print(f"  {time.perf_counter() - t0:.0f} s", flush=True)
    if want == "int8" and not graphs["int8"].exists():
        t0 = time.perf_counter()
        print(f"quantizing (dynamic int8 MatMul weights) -> {graphs['int8']}", flush=True)
        quantize_int8(graphs["fp32"], graphs["int8"])
        print(f"  {time.perf_counter() - t0:.0f} s", flush=True)
    if not keep_source and src.exists():
        import shutil

        shutil.rmtree(src)
    for g in graphs.values():
        if g.exists():
            size = g.stat().st_size + sum(p.stat().st_size for p in g.parent.glob(g.name + ".data"))
            print(f"  {g.name}: {size / 1e6:.0f} MB")
    return out


def fixtures_path(settings, name: str) -> Path | None:
    spec = _spec(settings, name)
    sub = (spec.get("subfolder") or "").strip("/")
    if sub not in FIXTURES:
        return None
    repo, path = FIXTURES[sub]
    dest = settings.path(spec["model_dir"]) / "fixtures" / Path(path).name
    if not dest.exists():
        hf_file(repo, path, dest)
    return dest


def check(model: LayaModel, fixtures: Path, limit: int | None = None) -> dict:
    """Replay reference rows; returns agreement and the largest differences."""
    data = json.loads(Path(fixtures).read_text(encoding="utf-8"))
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for row in data["rows"]:
        groups.setdefault(row["fixture_id"], []).append(row)
    ids_equal = markers_equal = argmax_equal = answers_equal = n = 0
    max_dlogit = max_dp = 0.0
    worst = None
    t_model = 0.0
    for fid, rows in list(groups.items())[:limit]:
        qs = [to_internal(r["question"]) for r in rows]
        built = [build_sequence(model.tok, rows[0]["state"], q, model.max_len, model.head_max_len) for q in qs]
        t0 = time.perf_counter()
        raw, act = model.run(built, [QTYPES[q["t"]] for q in qs])
        t_model += time.perf_counter() - t0
        for i, (r, q, (ids, markers)) in enumerate(zip(rows, qs, built)):
            n += 1
            ref_ids = json.loads(r["sequence_ids"]) if isinstance(r["sequence_ids"], str) else r["sequence_ids"]
            ids_equal += ids == ref_ids
            markers_equal += markers == r["marker_positions"]
            ref_raw = np.asarray(r["raw_logits"], dtype=np.float32)
            dl = float(np.abs(raw[i] - ref_raw).max()) if len(raw[i]) == len(ref_raw) else float("inf")
            p = calibrated(raw[i], q["t"], model.cfg)
            dp = float(np.abs(p - np.asarray(r["probabilities"])).max()) if len(p) == len(r["probabilities"]) else 1.0
            argmax_equal += int(p.argmax()) == int(np.argmax(r["probabilities"]))
            ans = decode(raw[i], act[i], q, model.cfg)
            ref = r["official_answer"]
            answers_equal += all(ans.get(k) == ref.get(k) for k in ("choice", "noul", "score", "probabilities"))
            if dp > max_dp:
                worst = {"row": r["row_id"], "dp": dp, "ours": [round(float(x), 4) for x in p],
                         "ref": [round(float(x), 4) for x in r["probabilities"]]}
            max_dlogit, max_dp = max(max_dlogit, dl), max(max_dp, dp)
    return {"rows": n, "fixtures": min(len(groups), limit or len(groups)), "token_ids_equal": ids_equal,
            "markers_equal": markers_equal, "argmax_equal": argmax_equal, "answers_equal_4dp": answers_equal,
            "max_abs_dlogit": round(max_dlogit, 6), "max_abs_dp": round(max_dp, 6), "worst": worst,
            "model_s": round(t_model, 2)}
