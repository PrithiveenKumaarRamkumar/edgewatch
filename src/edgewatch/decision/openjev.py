"""Client for the Jev wire API: POST /v1/systemone {state, model, questions[, images]}.

Works against OpenJev (any backend), TypeSafe's hosted Jev, and edgewatch's d1 server.
Shapes follow openjev/api.py and openjev/engine.py (OpenJev 0.7.x):
  noul   -> {"type": "noul", "noul": P(yes)}
  choice -> {"type": "choice", "choice", "probabilities": {option: p}, "confidence"}
  score  -> {"type": "score", "score", "legend": {"0": level}, "probabilities": {"0": p}, "confidence"}
OpenJev's score is the expected level; d1's is the median, so predictions use `probabilities`.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import httpx

from ..util import data_url


class OpenJevError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


@dataclass
class Answer:
    qid: str
    type: str
    p_yes: float | None = None                          # noul
    choice: str | None = None                           # choice
    score: float | None = None                          # score (server's own number)
    probabilities: dict[str, float] = field(default_factory=dict)
    legend: dict[str, str] = field(default_factory=dict)
    confidence: float | None = None

    @property
    def prediction(self):
        """bool for noul, option name for choice, level index for score."""
        if self.type == "noul":
            return None if self.p_yes is None else self.p_yes >= 0.5
        if self.type == "choice":
            if self.probabilities:
                return max(self.probabilities, key=self.probabilities.get)
            return self.choice
        if self.probabilities:
            return int(max(self.probabilities, key=lambda k: self.probabilities[k]))
        return None if self.score is None else int(round(self.score))

    def prob(self, label) -> float | None:
        """Probability of a label: True/False for noul, option for choice, level for score."""
        if self.type == "noul":
            if self.p_yes is None:
                return None
            return self.p_yes if bool(label) else 1.0 - self.p_yes
        return self.probabilities.get(str(label))

    def to_dict(self) -> dict:
        d = {"type": self.type, "prediction": self.prediction}
        if self.type == "noul":
            d["p_yes"] = self.p_yes
        else:
            d["probabilities"] = self.probabilities
            d["confidence"] = self.confidence
            if self.type == "score":
                d["score"] = self.score
        return d


@dataclass
class Decision:
    model: str
    answers: dict[str, Answer]
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    server_model_ms: float | None
    server_total_ms: float | None
    raw: dict = field(default_factory=dict, repr=False)

    def p(self, qid: str) -> float | None:
        a = self.answers.get(qid)
        return a.p_yes if a is not None else None

    def to_dict(self) -> dict:
        return {"model": self.model, "answers": {k: a.to_dict() for k, a in self.answers.items()},
                "input_tokens": self.input_tokens, "latency_ms": round(self.latency_ms, 1),
                "server_model_ms": self.server_model_ms, "server_total_ms": self.server_total_ms}


def parse_answer(qid: str, a: dict) -> Answer:
    t = a.get("type")
    probs = {str(k): float(v) for k, v in (a.get("probabilities") or {}).items()}
    conf = a.get("confidence")
    conf = float(conf) if conf is not None else None
    if t == "noul":
        return Answer(qid, t, p_yes=float(a["noul"]))
    if t == "choice":
        return Answer(qid, t, choice=a.get("choice"), probabilities=probs, confidence=conf)
    if t == "score":
        return Answer(qid, t, score=float(a["score"]) if a.get("score") is not None else None, probabilities=probs,
                      legend={str(k): str(v) for k, v in (a.get("legend") or {}).items()}, confidence=conf)
    return Answer(qid, t or "unknown")


def parse_server_timing(header: str | None) -> dict[str, float]:
    out = {}
    for name, dur in re.findall(r"(\w+);dur=([\d.]+)", header or ""):
        out[name] = float(dur)
    return out


def validate_questions(questions: dict, max_choices: int | None = None) -> None:
    if not questions:
        raise ValueError("no questions")
    for qid, q in questions.items():
        t = q.get("type")
        if t == "noul":
            continue
        if t == "choice":
            crit = q.get("criteria")
            if not isinstance(crit, dict) or not crit:
                raise ValueError(f"{qid}: a choice needs a non-empty criteria mapping")
            if max_choices and len(crit) > max_choices:
                raise ValueError(f"{qid}: {len(crit)} options, the backend allows {max_choices}")
        elif t == "score":
            crit = q.get("criteria")
            if not isinstance(crit, list) or not 1 <= len(crit) <= 10:
                raise ValueError(f"{qid}: a score needs 1 to 10 levels")
        else:
            raise ValueError(f"{qid}: unsupported question type {t!r} (noul, choice, score)")


class OpenJevClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "jev-latest", api_key: str | None = None,
                 timeout_s: float = 30.0, retries: int = 2, send_images: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.send_images = send_images
        self.retries = retries
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(headers=headers, timeout=httpx.Timeout(timeout_s, connect=5.0))

    def health(self) -> bool:
        try:
            return self._http.get(self.base_url + "/health").status_code == 200
        except httpx.HTTPError:
            return False

    def models(self) -> list[str]:
        r = self._http.get(self.base_url + "/v1/models")
        r.raise_for_status()
        data = r.json()
        return [m.get("name") or m.get("id") for m in data.get("models") or data.get("data") or []]

    def decide(self, state, questions: dict, images: list[bytes] | None = None, **extra) -> Decision:
        body = {"state": state, "model": self.model, "questions": questions}
        if images and self.send_images:
            body["images"] = [data_url(im) for im in images]
        body.update({k: v for k, v in extra.items() if v is not None})
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                r = self._http.post(self.base_url + "/v1/systemone", json=body)
            except httpx.HTTPError as e:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(0.5 * attempt)
                    continue
                raise OpenJevError(0, f"{type(e).__name__}: {e}") from None
            latency = (time.perf_counter() - t0) * 1e3
            if r.status_code in (429, 503, 529) and attempt < self.retries:
                attempt += 1
                time.sleep(min(float(r.headers.get("retry-after", "1") or 1), 5.0))
                continue
            if r.status_code >= 400:
                raise OpenJevError(r.status_code, _error_message(r))
            data = r.json()
            timing = parse_server_timing(r.headers.get("server-timing"))
            usage = data.get("usage") or {}
            answers = {qid: parse_answer(qid, a) for qid, a in (data.get("answers") or {}).items()}
            return Decision(data.get("model", self.model), answers, usage.get("input_tokens"),
                            usage.get("output_tokens"), latency, timing.get("model"), timing.get("total"), data)

    def close(self) -> None:
        self._http.close()


def _error_message(r: httpx.Response) -> str:
    try:
        d = r.json()
    except ValueError:
        return r.text[:300]
    detail = d.get("detail", d)
    if isinstance(detail, dict):
        return detail.get("message") or str(detail)
    if isinstance(detail, list):
        return "; ".join(f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg')}" for e in detail[:3])
    return str(detail)


def brier_noul(p: float | None, truth: bool) -> float:
    return float("nan") if p is None else (p - (1.0 if truth else 0.0)) ** 2


def is_finite(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))
