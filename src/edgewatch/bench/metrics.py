"""Scoring of typed answers against labels: accuracy, Brier score and calibration error.

Every answer, from OpenJev, d1 or a VLM answering directly, is reduced to the same form:
{"type", "prediction", "p_yes"} for noul and {"type", "prediction", "probabilities"} otherwise.
Direct VLM answers have no probabilities, so they are scored as one-hot (p = 1 on the answer);
their Brier score therefore also measures how costly overconfident mistakes are.

A labelled question with no usable answer (unparseable JSON, a missing field, an unknown option)
counts as wrong in the accuracy: the system had nothing to act on. It has no Brier score.
"""
from __future__ import annotations

import math
from collections import defaultdict


def _labels_of(q: dict) -> list[str]:
    if q["type"] == "choice":
        return list(q["criteria"])
    if q["type"] == "score":
        return [str(i) for i in range(len(q["criteria"]))]
    return ["true", "false"]


def score_one(qid: str, q: dict, truth, answer: dict | None) -> dict:
    row = {"qid": qid, "type": q["type"], "truth": truth, "pred": None, "correct": None, "p_truth": None,
           "brier": None, "abs_err": None}
    if truth is None:
        return row
    if answer is None:
        return _missing(row)
    pred = answer.get("prediction")
    row["pred"] = pred
    if q["type"] == "noul":
        y = bool(truth)
        p = answer.get("p_yes")
        if p is None and pred is not None:
            p = 1.0 if pred else 0.0
        if p is None:
            return _missing(row)
        row.update(correct=(p >= 0.5) == y, p_truth=p if y else 1 - p, brier=(p - (1.0 if y else 0.0)) ** 2, p_yes=p)
        return row
    labels = _labels_of(q)
    truth_s = str(truth)
    probs = {str(k): float(v) for k, v in (answer.get("probabilities") or {}).items()}
    if not probs and pred is not None:
        probs = {str(pred): 1.0}
    if not probs:
        return _missing(row)
    pred_s = max(probs, key=probs.get)
    row["pred"] = pred_s if q["type"] == "choice" else int(pred_s)
    row["correct"] = pred_s == truth_s
    row["p_truth"] = probs.get(truth_s, 0.0)
    row["brier"] = sum((probs.get(lab, 0.0) - (1.0 if lab == truth_s else 0.0)) ** 2 for lab in labels)
    if q["type"] == "score":
        row["abs_err"] = abs(int(pred_s) - int(truth))
    return row


def _missing(row: dict) -> dict:
    row.update(correct=False, missing=True)
    return row


def score_answers(labels: dict, answers: dict | None, questions: dict) -> list[dict]:
    answers = answers or {}
    return [score_one(qid, questions[qid], truth, answers.get(qid)) for qid, truth in labels.items() if qid in questions]


def ece(ps: list[float], ys: list[bool], bins: int = 10) -> float:
    """Expected calibration error of P(yes) against outcomes."""
    if not ps:
        return float("nan")
    buckets: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for p, y in zip(ps, ys):
        buckets[min(int(p * bins), bins - 1)].append((p, y))
    total = len(ps)
    return sum(len(b) / total * abs(sum(p for p, _ in b) / len(b) - sum(1 for _, y in b if y) / len(b))
               for b in buckets.values())


def aggregate(rows: list[dict]) -> dict:
    """Per question: n, accuracy, mean Brier, ECE (noul). Plus overall means."""
    by_q: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("correct") is not None:
            by_q[r["qid"]].append(r)
    out = {}
    for qid, rs in by_q.items():
        acc = sum(1 for r in rs if r["correct"]) / len(rs)
        answered = [r for r in rs if not r.get("missing")]
        d = {"n": len(rs), "accuracy": acc, "missing": len(rs) - len(answered),
             "brier": _mean(r["brier"] for r in answered)}
        if rs[0]["type"] == "noul":
            d["ece"] = ece([r["p_yes"] for r in answered], [bool(r["truth"]) for r in answered])
        out[qid] = d
    if out:
        out["_all"] = {"n": sum(v["n"] for v in out.values()),
                       "accuracy": _mean(v["accuracy"] for v in out.values()),
                       "brier": _mean(v["brier"] for v in out.values())}
    return out


def _mean(xs) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")
