"""Incident state machine, latched independently of the rolling frame buffer.

An incident keeps its trigger (with the descent kinematics measured at the time) and every
decision until it is resolved, so a long lie never turns into "no lowering in this window"
just because the fall scrolled out of the 20 s buffer.

  suspected --P(fell) or P(help) >= open--> confirmed --unresolved for escalate_after_s--> escalated
  suspected --P(fell) <= close and no help needed--> resolved (false_alarm)
  any open  --rose_up seen and P(on_floor) <= recovered_floor_max--> resolved (recovered)
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

from ..events import Event

OPENING_EVENTS = {"descent", "low_posture", "long_lie"}


@dataclass
class Incident:
    id: int
    opened_t: float
    trigger: Event
    status: str = "suspected"
    resolution: str | None = None
    opened_wall: float = field(default_factory=time.time)
    closed_t: float | None = None
    rose_up_seen: bool = False
    events: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    @property
    def open(self) -> bool:
        return self.status != "resolved"

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "resolution": self.resolution, "opened_t": self.opened_t,
                "opened_wall": self.opened_wall, "closed_t": self.closed_t, "trigger": self.trigger.to_dict(),
                "rose_up_seen": self.rose_up_seen, "events": self.events, "decisions": self.decisions[-5:],
                "history": self.history}


class IncidentManager:
    def __init__(self, cfg: dict, on_change=None):
        self.open_threshold = float(cfg.get("open_threshold", 0.6))
        self.close_threshold = float(cfg.get("close_threshold", 0.25))
        self.recovered_floor_max = float(cfg.get("recovered_floor_max", 0.3))
        self.escalate_after_s = float(cfg.get("escalate_after_s", 60))
        self.on_change = on_change
        self.incidents: list[Incident] = []
        self._ids = itertools.count(1)

    @property
    def current(self) -> Incident | None:
        for inc in reversed(self.incidents):
            if inc.open:
                return inc
        return None

    def _set(self, inc: Incident, status: str, t: float, why: str, resolution: str | None = None) -> None:
        if inc.status == status and resolution is None:
            return
        inc.history.append({"t": t, "from": inc.status, "to": status, "why": why})
        inc.status = status
        if status == "resolved":
            inc.resolution = resolution
            inc.closed_t = t
        if self.on_change:
            self.on_change(inc, why)

    def on_event(self, ev: Event) -> Incident | None:
        inc = self.current
        if ev.type in OPENING_EVENTS:
            if inc is None:
                inc = Incident(next(self._ids), ev.t, ev)
                inc.history.append({"t": ev.t, "from": None, "to": "suspected", "why": ev.type})
                self.incidents.append(inc)
                if self.on_change:
                    self.on_change(inc, f"opened by {ev.type}")
            else:
                inc.events.append(ev.to_dict())
                if ev.type == "long_lie":
                    self._set(inc, "escalated", ev.t, "long lie: still low")
            return inc
        if ev.type == "rose_up" and inc is not None:
            inc.rose_up_seen = True
            inc.events.append(ev.to_dict())
        return inc

    def on_decision(self, ev: Event, summary: dict, t: float) -> Incident | None:
        """summary: {'p_fell', 'p_on_floor', 'p_needs_help', ...} from one OpenJev decision."""
        p_fell, p_floor, p_help = summary.get("p_fell"), summary.get("p_on_floor"), summary.get("p_needs_help")
        inc = self.current
        if inc is None:
            if (p_fell or 0) >= self.open_threshold or (p_help or 0) >= self.open_threshold:
                inc = Incident(next(self._ids), t, ev, status="confirmed")
                inc.history.append({"t": t, "from": None, "to": "confirmed", "why": "decision on a check"})
                self.incidents.append(inc)
                if self.on_change:
                    self.on_change(inc, "opened by a decision")
            else:
                return None
        inc.decisions.append({"t": t, "event": ev.type, **summary})
        if inc.rose_up_seen and p_floor is not None and p_floor <= self.recovered_floor_max:
            self._set(inc, "resolved", t, "person got back up", resolution="recovered")
            return inc
        if (p_fell or 0) >= self.open_threshold or (p_help or 0) >= self.open_threshold:
            if inc.status == "suspected":
                self._set(inc, "confirmed", t, f"P(fell)={_f(p_fell)} P(help)={_f(p_help)}")
        elif (inc.status == "suspected" and p_fell is not None and p_fell <= self.close_threshold
              and (p_help is None or p_help <= self.close_threshold)):
            self._set(inc, "resolved", t, f"P(fell)={_f(p_fell)}", resolution="false_alarm")
        return inc

    def tick(self, t: float) -> None:
        inc = self.current
        if inc and inc.status in ("suspected", "confirmed") and not inc.rose_up_seen \
                and t - inc.opened_t >= self.escalate_after_s:
            self._set(inc, "escalated", t, f"unresolved for {t - inc.opened_t:.0f}s")


def _f(p) -> str:
    return "n/a" if p is None else f"{p:.2f}"
