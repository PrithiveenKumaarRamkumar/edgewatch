"""Laya (convaiinnovations/laya) in-process on ONNX Runtime: Jev-style typed decisions with no server.

Laya is a non-autoregressive decision model (ModernBERT encoder + decision head, Apache-2.0, Convai
Innovations). Each question is one sequence

    [CLS] {type} question: {instructions} [SEP] [MASK] option0 [MASK] option1 ... [SEP] state [SEP]

and its answer is the softmax of the logits at the option markers, divided by the checkpoint's fitted
temperature for that question type and option count. All questions of a call run as one batch.

`LayaDecider` has the OpenJevClient interface (decide / health / models / close), so the pipeline
and the benchmark use Laya exactly where they used OpenJev. Answers come back in the Jev wire
shape (noul -> P(true); choice/score -> probabilities and confidence).

Sequence building and decoding are laya 0.3.4's (Apache-2.0), as vendored in
litert-community/Laya-English-LiteRT's laya_host.py; `python -m edgewatch laya check` replays that
package's reference rows (official laya 0.3.4 outputs) through this code and the local ONNX graph.
The graph comes from edgewatch.decision.laya_onnx (`python -m edgewatch laya install`).
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from .openjev import Decision, parse_answer, validate_questions

QTYPES = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES = {v: k for k, v in QTYPES.items()}
MAX_OPTION_TOKENS = 48
MODEL_FILES = {"fp32": "model.onnx", "int8": "model_int8.onnx", "fp16": "model_fp16.onnx"}


# ------------------------------------------------------------------ prompt building (laya 0.3.4)

def render_criterion(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)


def render_options(q: dict) -> list[str]:
    """Option texts in label order; noul is always [false, true], so p[1] is P(true)."""
    t, crit = q["t"], q.get("crit")
    if t == "choice":
        return [k if v is None or v == "" else "%s: %s" % (k, render_criterion(v)) for k, v in crit.items()]
    if t == "score":
        return ["level %d: %s" % (i, render_criterion(c)) for i, c in enumerate(crit)]
    crit = crit or {}
    f, tr = crit.get("false"), crit.get("true")
    return ["false: " + (render_criterion(f) if f not in (None, "") else "no, the statement does not hold"),
            "true: " + (render_criterion(tr) if tr not in (None, "") else "yes, the statement holds")]


def to_internal(qdef: dict) -> dict:
    """Jev question {type, instructions, criteria} -> laya's {t, ins, crit}."""
    t = qdef["type"]
    crit = qdef.get("criteria")
    if t == "choice" and isinstance(crit, list):
        crit = {c: None for c in crit}
    ins = qdef["instructions"]
    return {"t": t, "ins": ins if isinstance(ins, str) else json.dumps(ins), "crit": crit}


def serialize_state(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


class LayaTokenizer:
    """The checkpoint's tokenizer.json through `tokenizers` (no transformers), encoding fragments
    without special tokens as laya's builder does; it inserts [CLS]/[SEP]/[MASK] itself."""

    def __init__(self, model_dir: str | Path):
        from tokenizers import Tokenizer

        d = Path(model_dir)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        cfg = _read_json(d / "tokenizer_config.json")

        def token(key, default):
            v = cfg.get(key, default)
            return v.get("content", default) if isinstance(v, dict) else (v or default)

        self.mask_token = token("mask_token", "[MASK]")
        ids = {}
        for key, default in (("mask", "[MASK]"), ("cls", "[CLS]"), ("sep", "[SEP]"), ("pad", "[PAD]")):
            tid = self.tok.token_to_id(token(f"{key}_token", default))
            if tid is None:
                raise ValueError(f"{d / 'tokenizer.json'}: no {key} token {token(f'{key}_token', default)!r}")
            ids[key] = tid
        self.mask_token_id, self.cls_token_id = ids["mask"], ids["cls"]
        self.sep_token_id, self.pad_token_id = ids["sep"], ids["pad"]
        self.vocab_size = self.tok.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids if text else []


def build_sequence(tok: LayaTokenizer, state, q: dict, max_len: int, head_max_len: int) -> tuple[list[int], list[int]]:
    """[CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP] -> (ids, markers)."""
    mask = tok.mask_token
    opts = render_options(q)
    head_ids = tok.encode("%s question: %s" % (q["t"], str(q["ins"]).replace(mask, " ")))
    opt_ids = [[tok.mask_token_id] + tok.encode(" " + o.replace(mask, " "))[:MAX_OPTION_TOKENS] for o in opts]
    budget = head_max_len - sum(len(o) for o in opt_ids)
    if budget < 16:  # too many / too long options: shrink every option evenly
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        budget = head_max_len - sum(len(o) for o in opt_ids)
    head_ids = head_ids[:max(8, budget)]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    room = max(0, max_len - len(ids) - 1)
    ids = ids + tok.encode(serialize_state(state).replace(mask, " "))[:room] + [tok.sep_token_id]
    return ids[:max_len], [m for m in markers if m < max_len]


# ------------------------------------------------------------------ decoding (laya 0.3.4)

def temp_bucket(qtype: str, k: int) -> str:
    return qtype + ":" + ("2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")


def softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def calibrated(raw: np.ndarray, qtype: str, cfg: dict) -> np.ndarray:
    logits = np.asarray(raw, dtype=np.float32).reshape(-1)
    temp = (cfg.get("temperature_by_options") or {}).get(temp_bucket(qtype, len(logits)),
                                                         (cfg.get("temperature") or [1.0, 1.0, 1.0])[QTYPES[qtype]])
    lo, hi = cfg.get("temperature_clamp") or (1e-3, None)
    temp = max(float(lo), float(temp)) if hi is None else min(max(float(lo), float(temp)), float(hi))
    z = logits / temp
    p = np.exp(z - z.max())
    return p / p.sum()


def confidence(p: np.ndarray) -> float:
    k = len(p)
    if k < 2:
        return 1.0
    ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum()
    return float(np.clip(1.0 - ent / math.log(k), 0.0, 1.0))


def decode(raw: np.ndarray, act_logits: np.ndarray, q: dict, cfg: dict) -> dict:
    """One answer in the Jev wire shape, rounded like laya's own (4 decimals)."""
    p = calibrated(raw, q["t"], cfg)
    action = {"act_probability": round(float(softmax(act_logits).reshape(-1)[0]), 4)}
    if q["t"] == "choice":
        keys = list(q["crit"])
        return {"type": "choice", "choice": keys[int(p.argmax())],
                "probabilities": {k: round(float(v), 4) for k, v in zip(keys, p)},
                "confidence": round(confidence(p), 4), "action": action}
    if q["t"] == "score":
        return {"type": "score", "score": round(float((np.arange(len(p)) * p).sum()), 4),
                "legend": {str(i): c for i, c in enumerate(q["crit"])},
                "probabilities": {str(i): round(float(v), 4) for i, v in enumerate(p)},
                "confidence": round(confidence(p), 4), "action": action}
    return {"type": "noul", "noul": round(float(p[1]), 4),
            "confidence": round(max(float(p[1]), 1.0 - float(p[1])), 4), "action": action}


# ------------------------------------------------------------------ model

def find_model(model_dir: str | Path, precision: str = "int8") -> Path:
    d = Path(model_dir)
    name = MODEL_FILES.get(precision, precision)
    for cand in (d / name, d / "onnx" / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Laya {precision} graph not found in {d} (expected {name}): "
                            "python -m edgewatch laya install")


def agent_config(model_dir: str | Path) -> dict:
    """rl_agent_config.json (laya's own layout and edgewatch exports) or the `laya` block of
    onnx-community's config.json: max_len, head_max_len and the fitted temperatures."""
    d = Path(model_dir)
    for cand in (d / "rl_agent_config.json", d / "config.json"):
        cfg = _read_json(cand)
        cfg = cfg.get("laya", cfg) if cand.name == "config.json" else cfg
        if cfg.get("max_len"):
            return cfg
    raise FileNotFoundError(f"{d}: no rl_agent_config.json or config.json with a 'laya' section")


class LayaModel:
    """Tokenizer + ONNX session + decoder for one checkpoint folder."""

    def __init__(self, model_dir: str | Path, precision: str = "int8", threads: int | None = None,
                 spinning: bool = False, name: str | None = None):
        from .. import winrt

        ort = winrt.import_onnxruntime()
        self._ort = ort
        self.model_dir = Path(model_dir)
        self.precision = precision
        self.path = find_model(self.model_dir, precision)
        self.cfg = agent_config(self.model_dir)
        self.max_len, self.head_max_len = int(self.cfg["max_len"]), int(self.cfg["head_max_len"])
        self.tok = LayaTokenizer(self.model_dir)
        self.name = name or f"laya-{self.model_dir.name}-{precision}"
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads or 0)
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if not spinning:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])
        self.load_s = time.perf_counter() - t0

    def encode(self, state, questions: dict) -> tuple[list[str], list[dict], list[tuple[list[int], list[int]]]]:
        qids, qs, rows = list(questions), [], []
        for qid in qids:
            q = to_internal(questions[qid])
            ids, markers = build_sequence(self.tok, state, q, self.max_len, self.head_max_len)
            if len(markers) != len(render_options(q)):
                raise ValueError(f"question {qid!r}: options do not fit in head_max_len={self.head_max_len} tokens")
            qs.append(q)
            rows.append((ids, markers))
        return qids, qs, rows

    def run(self, rows: list[tuple[list[int], list[int]]], qtypes: list[int], run_options=None):
        """Raw (marker logits per row, act logits) for prebuilt rows, one padded batch."""
        n, seq = len(rows), max(len(r[0]) for r in rows)
        k = max(2, max(len(r[1]) for r in rows))
        ids = np.full((n, seq), self.tok.pad_token_id, dtype=np.int64)
        att = np.zeros((n, seq), dtype=np.int64)
        mpos = np.zeros((n, k), dtype=np.int64)
        mmask = np.zeros((n, k), dtype=bool)
        for i, (r_ids, r_markers) in enumerate(rows):
            ids[i, :len(r_ids)] = r_ids
            att[i, :len(r_ids)] = 1
            mpos[i, :len(r_markers)] = r_markers
            mmask[i, :len(r_markers)] = True
        logits, act = self.session.run(None, {"input_ids": ids, "attention_mask": att, "marker_pos": mpos,
                                              "marker_mask": mmask, "qtype": np.asarray(qtypes, dtype=np.int64)},
                                       run_options)
        return [logits[i, :len(r[1])] for i, r in enumerate(rows)], act

    def predict(self, state, questions: dict, should_stop=None) -> dict:
        """Jev response shape: {model, answers: {qid: answer}, usage, timing_ms}."""
        t0 = time.perf_counter()
        if should_stop is not None and should_stop():
            raise LayaCancelled("cut short by a more urgent event")
        qids, qs, rows = self.encode(state, questions)
        t1 = time.perf_counter()
        ro, done = self._watch(should_stop)
        try:
            raw, act = self.run(rows, [QTYPES[q["t"]] for q in qs], ro)
        except Exception:
            if ro is not None and ro.terminate:
                raise LayaCancelled("cut short by a more urgent event") from None
            raise
        finally:
            if done is not None:
                done.set()
        t2 = time.perf_counter()
        answers = {qid: decode(raw[i], act[i], q, self.cfg) for i, (qid, q) in enumerate(zip(qids, qs))}
        return {"model": self.name, "answers": answers,
                "usage": {"input_tokens": sum(len(r[0]) for r in rows), "output_tokens": 0},
                "timing_ms": {"encode": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3,
                              "total": (time.perf_counter() - t0) * 1e3},
                "batch": [len(rows), max(len(r[0]) for r in rows)]}

    def _watch(self, should_stop):
        if should_stop is None:
            return None, None
        ro, done = self._ort.RunOptions(), threading.Event()

        def poll():
            while not done.wait(0.02):
                if should_stop():
                    ro.terminate = True
                    return

        threading.Thread(target=poll, name="laya-preempt", daemon=True).start()
        return ro, done

    def close(self) -> None:
        self.session = None


class LayaCancelled(RuntimeError):
    pass


class LayaDecider:
    """OpenJevClient-compatible: decide(state, questions) -> Decision, answered in-process."""

    send_images = False

    def __init__(self, model_dir: str | Path, precision: str = "int8", threads: int | None = None,
                 spinning: bool = False, name: str | None = None):
        self.model = LayaModel(model_dir, precision, threads, spinning, name)

    @property
    def name(self) -> str:
        return self.model.name

    def health(self) -> bool:
        return self.model.session is not None

    def models(self) -> list[str]:
        return [self.model.name]

    def decide(self, state, questions: dict, images=None, should_stop=None, **_) -> Decision:
        validate_questions(questions)
        t0 = time.perf_counter()
        res = self.model.predict(state, questions, should_stop=should_stop)
        latency = (time.perf_counter() - t0) * 1e3
        answers = {qid: parse_answer(qid, a) for qid, a in res["answers"].items()}
        return Decision(res["model"], answers, res["usage"]["input_tokens"], 0, latency,
                        res["timing_ms"]["model"], res["timing_ms"]["total"], res)

    def close(self) -> None:
        self.model.close()


def open_decider(settings, name: str, threads: int | None = None, spinning: bool | None = None) -> LayaDecider:
    """A Laya entry of configs/models.yaml `deciders` (backend: laya_onnx), opened in-process."""
    from ..models import decider_spec

    spec = decider_spec(settings, name)
    if spec.get("backend") != "laya_onnx":
        raise ValueError(f"{name} is a {spec.get('backend')} decider, not Laya")
    return LayaDecider(settings.path(spec["model_dir"]), spec.get("precision", "int8"),
                       threads if threads is not None else spec.get("threads"),
                       bool(spec.get("spinning", False) if spinning is None else spinning), name=name)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
