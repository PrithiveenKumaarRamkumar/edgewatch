"""Face tracks, smoothed emotions and emotion events.

The classifier answers per frame, and on a webcam its top emotion flickers from frame to frame (the
facial_reaction script prints that raw label). Each track therefore keeps:
  - probabilities smoothed with an exponential moving average (time constant smoothing_s),
  - a dominant emotion that changes only after the new top emotion has held for hold_s,
  - for a negative emotion (angry, disgust, fear, sad) that stays dominant for checkin_after_s, a
    check-in, at most once per checkin_cooldown_s: the counterpart of the fall profile's "are you okay?".
Events: face_entered, face_left, emotion_change, checkin (edgewatch.events.Event).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from ..events import Event
from .classifier import EMOTIONS, NEGATIVE
from .faces import Face


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class FaceTrack:
    id: int
    box: tuple[int, int, int, int]
    first_t: float
    last_t: float
    score: float = 0.0
    eyes: tuple | None = None
    hits: int = 1
    entered: bool = False
    probs: np.ndarray | None = None          # smoothed
    raw: np.ndarray | None = None            # last classification
    last_cls_t: float | None = None
    n_cls: int = 0
    dominant: str | None = None
    dominant_since: float | None = None
    candidate: str | None = None
    candidate_since: float | None = None
    negative_since: float | None = None
    negative_seen: list = field(default_factory=list)  # the negative emotions of the current streak
    labels: tuple = EMOTIONS                           # the classifier's label order
    last_checkin_t: float = -math.inf

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]

    def confidence(self) -> float | None:
        if self.probs is None or self.dominant is None:
            return None
        return float(self.probs[self.labels.index(self.dominant)])

    def to_dict(self, t: float) -> dict:
        return {"id": self.id, "box": list(self.box), "score": round(self.score, 3), "age_s": round(t - self.first_t, 1),
                "visible": t - self.last_t < 0.3,
                "emotions": None if self.probs is None else {k: round(float(p), 4) for k, p in zip(self.labels, self.probs)},
                "raw": None if self.raw is None else self.labels[int(np.argmax(self.raw))],
                "dominant": self.dominant, "confidence": None if self.confidence() is None else round(self.confidence(), 3),
                "for_s": None if self.dominant_since is None else round(t - self.dominant_since, 1),
                "negative_for_s": None if self.negative_since is None else round(t - self.negative_since, 1),
                "classified": self.n_cls}


class FaceTracker:
    def __init__(self, cfg: dict | None = None, labels=EMOTIONS):
        cfg = cfg or {}
        self.labels = tuple(labels)
        self.iou_threshold = float(cfg.get("iou_threshold", 0.3))
        self.max_missed_s = float(cfg.get("max_missed_s", 1.0))
        self.enter_after_s = float(cfg.get("enter_after_s", 0.5))
        self.smoothing_s = float(cfg.get("smoothing_s", 0.5))
        self.hold_s = float(cfg.get("hold_s", 0.8))
        wanted = tuple(cfg.get("negative", NEGATIVE))
        unknown = [e for e in wanted if e not in self.labels]
        if unknown:  # a typo or a label this model lacks would silently never trigger a check-in
            import sys

            print(f"[edgewatch] emotion.negative: {unknown} not among this model's labels {list(self.labels)}; "
                  "ignored", file=sys.stderr)
        self.negative = tuple(e for e in wanted if e in self.labels)
        self.checkin_after_s = float(cfg.get("checkin_after_s", 10))
        self.checkin_cooldown_s = float(cfg.get("checkin_cooldown_s", 60))
        self.tracks: dict[int, FaceTrack] = {}
        self._ids = itertools.count(1)

    # ------------------------------------------------------------ association
    def match(self, faces: list[Face], t: float) -> list[tuple[FaceTrack, Face]]:
        """Assign this frame's faces to tracks (greedy by IoU); faces left over start new tracks."""
        pairs = sorted(((iou(tr.box, f.box), tid, i) for tid, tr in self.tracks.items() for i, f in enumerate(faces)),
                       reverse=True)
        used_t, used_f, out = set(), set(), []
        for score, tid, i in pairs:
            if score < self.iou_threshold or tid in used_t or i in used_f:
                continue
            used_t.add(tid)
            used_f.add(i)
            tr, f = self.tracks[tid], faces[i]
            tr.box, tr.score, tr.eyes, tr.last_t = f.box, f.score, f.eyes, t
            tr.hits += 1
            out.append((tr, f))
        for i, f in enumerate(faces):
            if i not in used_f:
                tr = FaceTrack(next(self._ids), f.box, t, t, f.score, f.eyes, labels=self.labels)
                self.tracks[tr.id] = tr
                out.append((tr, f))
        return out

    def due(self, track: FaceTrack, t: float, period_s: float) -> bool:
        return track.last_cls_t is None or t - track.last_cls_t >= period_s - 1e-6

    # ------------------------------------------------------------ emotions
    def classified(self, track: FaceTrack, probs: np.ndarray, t: float) -> list[Event]:
        """Fold one classification into the track; returns the events it causes."""
        probs = np.asarray(probs, dtype=np.float64)
        if track.probs is None or track.last_cls_t is None:
            track.probs = probs.copy()
        else:
            a = 1.0 - math.exp(-max(0.0, t - track.last_cls_t) / max(self.smoothing_s, 1e-6))
            track.probs = track.probs + a * (probs - track.probs)
        track.raw, track.last_cls_t = probs, t
        track.n_cls += 1
        events = []
        top = track.labels[int(np.argmax(track.probs))]
        if top == track.dominant:
            track.candidate = None
        elif track.candidate != top:
            track.candidate, track.candidate_since = top, t
        if track.candidate is not None and t - track.candidate_since >= self.hold_s:
            prev = track.dominant
            track.dominant, track.dominant_since, track.candidate = track.candidate, track.candidate_since, None
            events.append(Event("emotion_change", t, track.id,
                                {"from": prev, "to": track.dominant, "confidence": round(track.confidence(), 3),
                                 "since_t": round(track.dominant_since, 2)}))
        if track.dominant in self.negative:  # one streak, even if it moves between negative emotions
            if track.negative_since is None:
                track.negative_since, track.negative_seen = track.dominant_since, []
            if track.dominant not in track.negative_seen:
                track.negative_seen.append(track.dominant)
            held = t - track.negative_since
            if held >= self.checkin_after_s and t - track.last_checkin_t >= self.checkin_cooldown_s:
                track.last_checkin_t = t
                events.append(Event("checkin", t, track.id, {"emotion": track.dominant, "streak": list(track.negative_seen),
                                                             "for_s": round(held, 1),
                                                             "confidence": round(track.confidence(), 3)}))
        else:
            track.negative_since, track.negative_seen = None, []
        return events

    # ------------------------------------------------------------ lifecycle
    def lifecycle(self, t: float) -> list[Event]:
        """face_entered once a track has lasted enter_after_s; face_left (and the track dropped) after
        max_missed_s without a detection."""
        events = []
        for tid, tr in list(self.tracks.items()):
            if t - tr.last_t > self.max_missed_s:
                if tr.entered:
                    events.append(Event("face_left", t, tid, {"seen_s": round(tr.last_t - tr.first_t, 1),
                                                              "last": tr.dominant}))
                del self.tracks[tid]
            elif not tr.entered and tr.last_t - tr.first_t >= self.enter_after_s and tr.hits >= 3:
                tr.entered = True
                events.append(Event("face_entered", t, tid, {"box": list(tr.box)}))
        return events

    def visible(self, t: float) -> list[FaceTrack]:
        return [tr for tr in self.tracks.values() if t - tr.last_t < 0.3 and tr.entered]

    def primary(self, t: float) -> FaceTrack | None:
        """The face the dashboard features: the largest one in view."""
        vis = self.visible(t)
        return max(vis, key=lambda tr: tr.area) if vis else None
