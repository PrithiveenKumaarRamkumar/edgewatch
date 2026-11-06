"""On-demand semantics for one event: keyframes -> VLM description -> evidence -> OpenJev decision."""
from __future__ import annotations

import time

from .buffer import BufferedFrame
from .decision.evidence import build_state
from .decision.openjev import Decision, OpenJevClient, OpenJevError, validate_questions
from .events import Event
from .vlm import open_vlm
from .vlm.base import VLMResult
from .vlm.images import fmt_times, pack_keyframes


def summarize_decision(decision: Decision | None) -> dict:
    if decision is None:
        return {}
    out = {"p_fell": decision.p("fell"), "p_on_floor": decision.p("on_floor"),
           "p_needs_help": decision.p("needs_help"), "p_person": decision.p("person_present")}
    for qid in ("posture", "descent", "concern"):
        if qid in decision.answers:
            out[qid] = decision.answers[qid].prediction
    return out


NO_VLM = ("none", "off", None)


class SemanticEngine:
    def __init__(self, settings, vlm_name: str | None = None, log_dir=None, manage: bool | None = None):
        sem = settings.pipeline.get("semantic", {})
        jcfg = settings.pipeline.get("openjev", {})
        name = vlm_name or sem.get("vlm", "smolvlm-500m")
        if name in NO_VLM:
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
        self.questions = settings.questions["questions"]
        validate_questions(self.questions)
        self.prompts = settings.questions.get("prompts", {})
        self.scene = settings.pipeline.get("scene", "home")
        self.mode = sem.get("multi_image", "auto")
        self.max_side = int(sem.get("image_max_side", 512))
        self.max_tokens = int(sem.get("max_tokens", 96))
        self.temperature = float(sem.get("temperature", 0.1))
        self.state_max_chars = int(sem.get("state_max_chars", 1200))
        self.offsets = [float(x) for x in sem.get("keyframe_offsets", [-3.0, -1.0, 0.0, 1.0])]

    @property
    def vlm_name(self) -> str:
        return self.spec["name"]

    def _images(self, frames: list[BufferedFrame], t_ref: float):
        times = [f.t - t_ref for f in frames]
        return pack_keyframes([f.jpeg for f in frames], times, int(self.spec.get("max_images", 1)), self.mode,
                              self.max_side), times

    def analyze(self, event: Event, frames: list[BufferedFrame], context: str | None = None) -> dict:
        t0 = time.perf_counter()
        images, times = self._images(frames, event.t)
        if self.handle is None:
            vlm = VLMResult("", "none", 0.0)
        else:
            prompt = self.prompts.get("narrate", "Describe the people in these frames.").format(times=fmt_times(times))
            vlm = self.handle.client.chat(images, prompt, max_tokens=self.max_tokens, temperature=self.temperature)
        t_vlm = time.perf_counter()
        state = build_state(self.scene, event, vlm.text or None, self.vlm_name, times, context, self.state_max_chars)
        decision, jev_error = None, None
        if self.jev is not None and not vlm.error:
            try:
                decision = self.jev.decide(state, self.questions, images=images)
            except OpenJevError as e:
                jev_error = str(e)
        t_end = time.perf_counter()
        return {"event": event.to_dict(), "frames_t": [round(x, 2) for x in times], "n_images_sent": len(images),
                "vlm": vlm.to_dict(), "state": state, "decision": decision.to_dict() if decision else None,
                "summary": summarize_decision(decision), "jev_error": jev_error,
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
            if self.handle is not None:
                self.handle.close()
        finally:
            if self.jev:
                self.jev.close()
