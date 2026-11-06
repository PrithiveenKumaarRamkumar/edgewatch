"""Event rules on top of the tracker: they decide when to wake the VLM and OpenJev.

The rules only trigger checks; they do not decide "fall". Their measurements (how far and how
fast the person went down, from the tracker's full-rate history) go into the evidence that
OpenJev reads. A descent is timed when the box settles, from the first frame after the head-top
left its standing level (10% of the drop) to the first frame at 90% of the drop.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

PRIORITY = {"descent": 100, "query": 95, "long_lie": 90, "low_posture": 80, "recheck": 75, "rose_up": 70,
            "camera_moved": 40, "person_entered": 20, "person_left": 20, "periodic": 10}


@dataclass
class Event:
    type: str
    t: float                      # when it happened (for a descent: when the person reached the low position)
    track_id: int | None = None
    details: dict = field(default_factory=dict)
    wall: float = field(default_factory=time.time)

    @property
    def priority(self) -> int:
        return PRIORITY.get(self.type, 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["details"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.details.items()}
        return d


@dataclass
class _TrackState:
    standing_h: float | None = None
    low_since: float | None = None
    low_reported: bool = False
    long_lie_reported: bool = False
    high_since: float | None = None
    pending: dict | None = None
    cooldown_until: float = -math.inf
    entered_reported: bool = False
    vanish_reported: bool = False


class EventDetector:
    def __init__(self, cfg: dict):
        d = cfg.get("descent", {})
        self.window_s = float(d.get("window_s", 2.0))
        self.min_drop = float(d.get("min_drop_frac", 0.40))
        self.settle_s = float(d.get("settle_s", 0.3))
        self.max_wait_s = float(d.get("max_wait_s", 1.2))
        self.cooldown_s = float(d.get("cooldown_s", 5.0))
        lp = cfg.get("low_posture", {})
        self.aspect_min = float(lp.get("aspect_min", 1.0))
        self.h_frac_max = float(lp.get("height_frac_max", 0.55))
        self.low_min_s = float(lp.get("min_duration_s", 2.0))
        self.long_lie_s = float(cfg.get("long_lie_s", 30))
        ru = cfg.get("rose_up", {})
        self.rose_frac = float(ru.get("height_frac_min", 0.8))
        self.rose_min_s = float(ru.get("min_duration_s", 1.0))
        self.min_age = float(cfg.get("presence", {}).get("min_track_age_s", 1.0))
        self.periodic_s = float(cfg.get("periodic_s", 0) or 0)
        ma = cfg.get("motion_alarm", {}) or {}
        self.alarm_frac = float(ma.get("drop_frac", 0.15))
        self.alarm_window_s = float(ma.get("window_s", 0.6))
        self._last_periodic: float | None = None
        self._state: dict[int, _TrackState] = {}

    def state(self, track_id: int) -> _TrackState | None:
        return self._state.get(track_id)

    def reset(self) -> None:
        self._state.clear()

    def update(self, tracks, removed, t: float, missing=()) -> list[Event]:
        events: list[Event] = []
        for tr in missing:
            st = self._state.get(tr.id)
            if st is not None and tr.label == "person":
                events += self._vanished(tr, st, t)
        for tr in tracks:
            if tr.label != "person":
                continue
            st = self._state.setdefault(tr.id, _TrackState())
            st.vanish_reported = False
            self._update_standing(tr, st, t)
            if not st.entered_reported and tr.last_t - tr.first_t >= self.min_age:
                st.entered_reported = True
                events.append(Event("person_entered", t, tr.id, {"box": [round(v) for v in tr.box]}))
            events += self._descent(tr, st, t)
            events += self._posture(tr, st, t)
        for tr in removed:
            st = self._state.pop(tr.id, None)
            if st and st.entered_reported:
                events.append(Event("person_left", t, tr.id, {"was_low": st.low_since is not None}))
        if self.periodic_s > 0:
            if self._last_periodic is None:
                self._last_periodic = t
            elif t - self._last_periodic >= self.periodic_s:
                self._last_periodic = t
                events.append(Event("periodic", t))
        return events

    def moving_down(self, tracks, t: float) -> bool:
        """A person's head-top dropped by drop_frac of their standing height within window_s: the first
        fraction of a second of what may become a fall, well before a descent can be confirmed. The
        pipeline uses it to stop background VLM work so the detector times the descent at full rate."""
        for tr in tracks:
            st = self._state.get(tr.id)
            if tr.label != "person" or st is None or not st.standing_h:
                continue
            tops = [b[1] for ti, b in tr.history if ti >= t - self.alarm_window_s]
            if len(tops) >= 2 and tr.box[1] - min(tops) >= self.alarm_frac * st.standing_h:
                return True
        return False

    # ------------------------------------------------------------ rules

    def _update_standing(self, tr, st: _TrackState, t: float) -> None:
        """Standing height: 80th percentile of upright boxes from 4 s to 0.4 s ago (the most recent
        frames are left out so the start of a fall never lowers the reference)."""
        hs = [b[3] - b[1] for ti, b in tr.history
              if t - 4.0 <= ti <= t - 0.4 and (b[3] - b[1]) > 0 and (b[2] - b[0]) / (b[3] - b[1]) <= 0.75]
        if len(hs) >= 3:
            hs.sort()
            st.standing_h = hs[int(0.8 * (len(hs) - 1))]

    def _descent(self, tr, st: _TrackState, t: float) -> list[Event]:
        H = st.standing_h
        if H is None or H <= 0:
            return []
        if st.pending is None:
            if t < st.cooldown_until:
                return []
            hist = [b[1] for ti, b in tr.history if ti >= t - self.window_s]
            if len(hist) < 3:
                return []
            drop = tr.box[1] - min(hist)
            if drop >= self.min_drop * H and (tr.aspect >= 0.75 or tr.h <= 0.65 * H):
                st.pending = {"t_cross": t}
            return []
        recent = [b[1] for ti, b in tr.history if ti >= t - self.settle_s]
        settled = len(recent) >= 2 and max(recent) - min(recent) <= 0.05 * H
        if not (settled or t - st.pending["t_cross"] >= self.max_wait_s):
            return []
        t_cross = st.pending["t_cross"]
        st.pending = None
        full = [(ti, b[1]) for ti, b in tr.history]
        pre = [(ti, y) for ti, y in full if t_cross - self.window_s <= ti <= t_cross]
        if not pre:
            return []
        t_top, top_min = min(pre, key=lambda p: p[1])
        end_tops = [y for ti, y in full if ti >= t - self.settle_s] or [tr.box[1]]
        top_end = float(np.median(end_tops))
        drop_total = top_end - top_min
        if drop_total < 0.8 * self.min_drop * H:
            st.cooldown_until = t + 1.0  # went down and straight back up (picking something up)
            return []
        lo, hi = top_min + 0.1 * drop_total, top_min + 0.9 * drop_total
        seq = [(ti, y) for ti, y in full if ti >= t_top]
        t_end = next((ti for ti, y in seq if y >= hi), seq[-1][0])
        t_start = max((ti for ti, y in seq if ti <= t_end and y <= lo), default=t_top)
        speeds = [(y2 - y1) / (t2 - t1) / H for (t1, y1), (t2, y2) in zip(seq, seq[1:])
                  if t2 > t1 and t_start <= t1 and t2 <= t_end + 1e-9]
        st.cooldown_until = t + self.cooldown_s
        return [Event("descent", t_end, tr.id, {
            "duration_s": max(0.0, t_end - t_start), "drop_frac": drop_total / H, "standing_h_px": H,
            "h_now_px": tr.h, "h_frac_now": tr.h / H, "aspect_now": tr.aspect,
            "t_start": t_start, "t_end": t_end, "t_start_rel": t_start - t_end, "t_end_rel": 0.0,
            "peak_speed_hps": max(speeds, default=0.0), "emitted_t": t, "detect_delay_s": t - t_end})]

    def _vanished(self, tr, st: _TrackState, t: float, wait_s: float = 0.4) -> list[Event]:
        """The detector lost a person part-way down (on the demo, YOLOv8n's score fell below 0.4 as the
        person crouched and rolled). Emit a descent from the partial trajectory; the VLM looks next."""
        H = st.standing_h
        if st.vanish_reported or H is None or tr.missed_since is None or t - tr.missed_since < wait_s:
            return []
        if t < st.cooldown_until:
            return []
        hist = [(ti, b[1]) for ti, b in tr.history if ti >= tr.last_t - self.window_s]
        if len(hist) < 3:
            return []
        t_top, top_min = min(hist, key=lambda p: p[1])
        top_last = tr.box[1]
        drop = top_last - top_min
        before = [y for ti, y in hist if ti <= tr.last_t - 0.5]
        moving_down = bool(before) and top_last - before[-1] >= 0.1 * H
        if drop < 0.25 * H or not (moving_down or st.pending):
            return []
        st.vanish_reported, st.pending = True, None
        st.cooldown_until = t + self.cooldown_s
        seq = [(ti, y) for ti, y in hist if ti >= t_top]
        t_start = max((ti for ti, y in seq if y <= top_min + 0.1 * drop), default=t_top)
        speeds = [(y2 - y1) / (t2 - t1) / H for (t1, y1), (t2, y2) in zip(seq, seq[1:]) if t2 > t1]
        return [Event("descent", tr.last_t, tr.id, {
            "lost_during_descent": True, "duration_s": max(0.0, tr.last_t - t_start), "drop_frac": drop / H,
            "standing_h_px": H, "h_now_px": tr.h, "h_frac_now": tr.h / H, "aspect_now": tr.aspect,
            "t_start": t_start, "t_end": tr.last_t, "t_start_rel": t_start - tr.last_t, "t_end_rel": 0.0,
            "peak_speed_hps": max(speeds, default=0.0), "missing_for_s": t - tr.missed_since, "emitted_t": t,
            "detect_delay_s": t - tr.last_t})]

    def _posture(self, tr, st: _TrackState, t: float) -> list[Event]:
        H = st.standing_h
        h_frac = tr.h / H if H else None
        low = tr.aspect >= self.aspect_min or (h_frac is not None and h_frac <= self.h_frac_max)
        out: list[Event] = []
        if low:
            st.high_since = None
            if st.low_since is None:
                st.low_since = t
            low_for = t - st.low_since
            if not st.low_reported and low_for >= self.low_min_s:
                st.low_reported = True
                out.append(Event("low_posture", t, tr.id, {"low_for_s": low_for, "aspect": tr.aspect, "h_frac": h_frac}))
            if st.low_reported and not st.long_lie_reported and low_for >= self.long_lie_s:
                st.long_lie_reported = True
                out.append(Event("long_lie", t, tr.id, {"low_for_s": low_for, "aspect": tr.aspect, "h_frac": h_frac}))
        elif st.low_since is not None:
            upright = (h_frac is not None and h_frac >= self.rose_frac) or tr.aspect <= 0.6
            if not upright:
                st.high_since = None  # kneeling or getting up: the low episode goes on
            else:
                if st.high_since is None:
                    st.high_since = t
                if t - st.high_since >= self.rose_min_s:
                    if st.low_reported:
                        out.append(Event("rose_up", t, tr.id, {"low_for_s": st.high_since - st.low_since,
                                                                "h_frac": h_frac}))
                    st.low_since, st.high_since = None, None
                    st.low_reported = st.long_lie_reported = False
        return out


class CameraMotionMonitor:
    """Detects the camera being moved or bumped (phase correlation against a slowly updated
    reference); events from the shift itself are suppressed for `suppress_s`."""

    def __init__(self, shift_px: float = 12, check_every_s: float = 1.0, suppress_s: float = 3.0, scale: float = 0.125):
        self.shift_px = float(shift_px)
        self.check_every_s = float(check_every_s)
        self.suppress_s = float(suppress_s)
        self.scale = float(scale)
        self._ref: np.ndarray | None = None
        self._last = -math.inf
        self._hits = 0
        self.suppress_until = -math.inf

    def suppressed(self, t: float) -> bool:
        return t < self.suppress_until

    def update(self, frame_bgr: np.ndarray, t: float) -> Event | None:
        import cv2

        if t - self._last < self.check_every_s:
            return None
        self._last = t
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._ref is None or self._ref.shape != small.shape:
            self._ref = small
            return None
        (dx, dy), response = cv2.phaseCorrelate(self._ref, small)
        shift = math.hypot(dx, dy) / self.scale
        diff = float(np.mean(np.abs(small - self._ref)))
        moved = (shift > self.shift_px and response > 0.05) or (response < 0.03 and diff > 25.0)
        if moved:
            self._hits += 1
            if self._hits >= 2:
                self._hits = 0
                self._ref = small
                self.suppress_until = t + self.suppress_s
                return Event("camera_moved", t, None, {"shift_px": round(shift, 1), "response": round(float(response), 3),
                                                       "mean_diff": round(diff, 1)})
        else:
            self._hits = 0
            self._ref = 0.95 * self._ref + 0.05 * small  # follow slow lighting changes
        return None
