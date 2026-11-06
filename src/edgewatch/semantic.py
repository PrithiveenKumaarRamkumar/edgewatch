"""On-demand semantics for one event: keyframes -> VLM description -> evidence -> OpenJev decision.

When OpenJev is not reachable and openjev.fallback is "vlm_direct", one VLM call returns both a
short description and the typed answers as JSON (scored as certain, no probabilities). Results
always say which source answered ("openjev" or "vlm-direct"), and OpenJev is re-checked every 30 s.
In that fallback, "fell" and "descent" come from the tracker's descent speed (apply_motion), because
small VLMs cannot judge them from a few frames.
"""
from __future__ import annotations

import json
import re
import time

from .buffer import BufferedFrame
from .decision.evidence import build_state
from .decision.openjev import Decision, OpenJevClient, OpenJevError, validate_questions
from .events import Event
from .vlm import open_vlm
from .vlm.base import VLMResult
from .vlm.images import fmt_times, pack_keyframes

NO_VLM = ("none", "off", None)


def summarize_decision(decision: Decision | None) -> dict:
    if decision is None:
        return {}
    out = {"p_fell": decision.p("fell"), "p_on_floor": decision.p("on_floor"),
           "p_needs_help": decision.p("needs_help"), "p_person": decision.p("person_present")}
    for qid in ("posture", "descent", "concern"):
        if qid in decision.answers:
            out[qid] = decision.answers[qid].prediction
    return out


DOWN_POSTURES = ("lying", "kneeling", "none")


def apply_motion(answers: dict, motion: dict | None, fast_peak_hps: float = 0.85) -> tuple[dict, dict | None]:
    """VLM-direct only: "fell" and "descent" from the tracker; whether the person is down now (on the
    floor, lying, kneeling, or gone from view) from the VLM. Fell = down now, and the head dropped
    fast or the detector lost the person part-way down.

    Measured on the demo footage (17 descents over live runs and clip replays): LFM2.5-VL-450M gives
    the same "fell" answer to the fall and to the sit-downs whatever the prompt wording (all true with
    one phrasing, all false with another). The tracker's peak descent speed: falls 0.96-2.20, sit-downs
    0.50-0.77 standing heights per second, except one fall timed at ~5 fps that read 0.72. Duration
    separates them worse (a contended run timed the 0.70 s fall at 2.07 s). YOLOv8n lost the person
    part-way down in 5 of 8 falls (that 0.72 one included) and in none of 9 sit-downs. Calibrated on
    that footage only; a missed fall costs more than an extra check-in, so either sign is enough.
    """
    m = motion or {}
    peak = float(m["peak_speed_hps"]) if m.get("peak_speed_hps") is not None else 0.0  # numpy from the tracker
    lost = bool(m.get("lost_during_descent"))
    if not answers or (peak <= 0 and not lost):
        return answers, None
    fast = bool(peak >= fast_peak_hps)
    floor = (answers.get("on_floor") or {}).get("prediction")
    posture = (answers.get("posture") or {}).get("prediction")
    down = floor is True or posture in DOWN_POSTURES
    fell = down and (fast or lost)
    kind = "uncontrolled" if fast or lost else "controlled"
    out = dict(answers)
    out["fell"] = {"type": "noul", "prediction": fell, "p_yes": 1.0 if fell else 0.0, "by": "tracker"}
    out["descent"] = {"type": "choice", "prediction": kind, "probabilities": {kind: 1.0}, "by": "tracker"}
    dur = m.get("duration_s")
    return out, {"peak_speed_hps": round(peak, 2), "duration_s": None if dur is None else round(float(dur), 2),
                 "threshold_hps": fast_peak_hps, "fast": fast, "lost": lost, "down": down}


POSTURE_WORDS = {"standing": "standing", "sitting": "sitting", "lying": "lying down",
                 "kneeling": "kneeling or crouching"}


def describe_answers(answers: dict) -> str | None:
    """One line from the typed answers, for when the VLM leaves the description out (LFM2.5-VL-450M
    drops a description field listed last, and overruns any word limit when it is listed first)."""
    if not answers:
        return None
    posture = (answers.get("posture") or {}).get("prediction")
    if (answers.get("person_present") or {}).get("prediction") is False or posture == "none":
        return "No person visible."
    floor = (answers.get("on_floor") or {}).get("prediction")
    parts = [POSTURE_WORDS[posture]] if posture in POSTURE_WORDS else []
    parts += ["on the floor"] if floor is True else (["not on the floor"] if floor is False else [])
    return f"Person {', '.join(parts)}." if parts else None


def summarize_direct(answers: dict) -> dict:
    out = {}
    for qid, key in (("fell", "p_fell"), ("on_floor", "p_on_floor"), ("needs_help", "p_needs_help"),
                     ("person_present", "p_person")):
        if qid in answers:
            out[key] = answers[qid].get("p_yes")
    for qid in ("posture", "descent", "concern"):
        if qid in answers:
            out[qid] = answers[qid].get("prediction")
    return out


class SemanticEngine:
    def __init__(self, settings, vlm_name: str | None = None, log_dir=None, manage: bool | None = None,
                 handle=None):
        """handle: an already-open VLMHandle to use (and leave open): the replay benchmark loads each
        model once and shares it across clips, which in-process backends cannot do through a URL."""
        sem = settings.pipeline.get("semantic", {})
        jcfg = settings.pipeline.get("openjev", {})
        name = vlm_name or sem.get("vlm", "smolvlm-500m")
        self._owns_handle = handle is None
        if handle is not None:
            self.spec, self.handle = handle.spec, handle
        elif name in NO_VLM:
            # detector-only decisions: the cheapest arm of the benchmark, and a fallback when no VLM can run
            self.spec, self.handle = {"name": "none", "max_images": 8}, None
        else:
            self.spec = settings.vlm_spec(name)
            self.handle = open_vlm(self.spec, settings, threads=sem.get("threads"),
                                   manage=sem.get("manage_server", True) if manage is None else manage,
                                   base_url=sem.get("base_url"), log_dir=log_dir)
        self.jev = None
        if jcfg.get("enabled", True):
            self.jev = OpenJevClient(jcfg.get("base_url", "http://127.0.0.1:8080"), jcfg.get("model", "jev-latest"),
                                     jcfg.get("api_key"), jcfg.get("timeout_s", 30), send_images=jcfg.get("send_images", False))
        self.fallback = jcfg.get("fallback", "none")
        self._jev_ok: bool | None = None
        self._jev_checked = 0.0
        self.questions = settings.questions["questions"]
        validate_questions(self.questions)
        self.prompts = settings.questions.get("prompts", {})
        self.scene = settings.pipeline.get("scene", "home")
        self.mode = sem.get("multi_image", "auto")
        self.max_side = int(sem.get("image_max_side", 512))
        self.max_tokens = int(sem.get("max_tokens", 96))
        self.direct_max_tokens = int(sem.get("direct_max_tokens", 180))
        self.direct_style = sem.get("direct_prompt", "full")  # full | compact (shorter, measured less accurate)
        dm = sem.get("direct_motion", {}) or {}
        self.motion_enabled = bool(dm.get("enabled", True))
        self.motion_fast_hps = float(dm.get("fast_peak_hps", 0.85))
        self.temperature = float(sem.get("temperature", 0.1))
        self.state_max_chars = int(sem.get("state_max_chars", 1200))
        self.offsets = [float(x) for x in sem.get("keyframe_offsets", [-3.0, -1.0, 0.0, 1.0])]
        self.openjev_available()  # so the dashboard shows the right decision source from the start

    @property
    def vlm_name(self) -> str:
        return self.spec["name"]

    def openjev_available(self) -> bool:
        if self.jev is None:
            return False
        now = time.time()
        if self._jev_ok is None or now - self._jev_checked > 30:
            self._jev_ok, self._jev_checked = self.jev.health(), now
        return bool(self._jev_ok)

    @property
    def decision_source(self) -> str:
        if self.openjev_available():
            return "openjev"
        return "vlm-direct" if self.fallback == "vlm_direct" and self.handle is not None else "none"

    def _images(self, frames: list[BufferedFrame], t_ref: float):
        times = [f.t - t_ref for f in frames]
        return pack_keyframes([f.jpeg for f in frames], times, int(self.spec.get("max_images", 1)), self.mode,
                              self.max_side), times

    def analyze(self, event: Event, frames: list[BufferedFrame], context: str | None = None,
                should_stop=None, decide: bool = True, motion: dict | None = None) -> dict:
        """decide=False only refreshes the description (cheap periodic checks); should_stop lets a more
        urgent event cut a running generation short; motion is the latest descent's measurements."""
        t0 = time.perf_counter()
        images, times = self._images(frames, event.t)
        source = self.decision_source if decide else "none"
        decision, answers, jev_error, motion_used = None, None, None, None
        if source == "vlm-direct":
            from .bench.vlm_bench import direct_prompt, direct_prompt_compact, parse_direct

            header = self.prompts.get("direct", "").format(times=fmt_times(times))
            build = direct_prompt_compact if self.direct_style == "compact" else direct_prompt
            prompt = build(self.questions, header, with_description=True)
            vlm = self.handle.client.chat(images, prompt, system=self.prompts.get("direct_system"),
                                          max_tokens=self.direct_max_tokens, temperature=0.0, should_stop=should_stop)
            answers, _ = parse_direct(vlm.text, self.questions)
            if self.motion_enabled:
                answers, motion_used = apply_motion(answers, motion, self.motion_fast_hps)
            description = _json_field(vlm.text, "description") or describe_answers(answers)
            t_vlm = time.perf_counter()
            state = build_state(self.scene, event, description or vlm.text, self.vlm_name, times, context,
                                self.state_max_chars)
            summary = summarize_direct(answers)
            model = f"{self.vlm_name} (direct)" + (" + tracker speed" if motion_used else "")
            decision_dict = {"model": model, "answers": answers, "latency_ms": 0.0}
            t_end = t_vlm
        else:
            if self.handle is None:
                vlm = VLMResult("", "none", 0.0)
            else:
                prompt = self.prompts.get("narrate", "Describe the people in these frames.").format(times=fmt_times(times))
                vlm = self.handle.client.chat(images, prompt, max_tokens=self.max_tokens, temperature=self.temperature,
                                              should_stop=should_stop)
            description = vlm.text
            t_vlm = time.perf_counter()
            state = build_state(self.scene, event, vlm.text or None, self.vlm_name, times, context, self.state_max_chars)
            if source == "openjev" and not vlm.error:
                try:
                    decision = self.jev.decide(state, self.questions, images=images)
                except OpenJevError as e:
                    jev_error = str(e)
                    self._jev_ok = None
            t_end = time.perf_counter()
            summary = summarize_decision(decision)
            decision_dict = decision.to_dict() if decision else None
        return {"event": event.to_dict(), "frames_t": [round(x, 2) for x in times], "n_images_sent": len(images),
                "vlm": vlm.to_dict(), "description": description, "state": state, "decision": decision_dict,
                "decision_source": source if (decision_dict or source == "vlm-direct") else "none",
                "summary": summary, "jev_error": jev_error, "preempted": bool(vlm.stages.get("preempted")),
                "motion": motion_used,
                "timings_ms": {"vlm": (t_vlm - t0) * 1e3, "openjev": (t_end - t_vlm) * 1e3, "total": (t_end - t0) * 1e3}}

    def ask(self, question: str, frames: list[BufferedFrame], t_ref: float) -> dict:
        if self.handle is None:
            raise RuntimeError("no VLM configured (semantic.vlm is none)")
        images, times = self._images(frames, t_ref)
        prompt = f"{question}\n(Camera frames at {fmt_times(times)} relative to now.)"
        res = self.handle.client.chat(images, prompt, max_tokens=max(self.max_tokens, 160), temperature=self.temperature)
        return {"question": question, "answer": res.text, "frames_t": [round(x, 2) for x in times], "vlm": res.to_dict()}

    def close(self) -> None:
        try:
            if self.handle is not None and self._owns_handle:
                self.handle.close()
        finally:
            if self.jev:
                self.jev.close()


def _json_field(text: str, key: str) -> str | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            v = json.loads(m.group(0)).get(key)
            return str(v) if v else None
        except ValueError:
            pass
    m = re.search(rf'"{key}"\s*:\s*"([^"]*)', text or "")
    return m.group(1) if m else None
