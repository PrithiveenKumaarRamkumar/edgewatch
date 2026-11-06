"""Two-tier IoU tracker built for falls.

Measured on the demo: YOLOv8n's person score fell from 0.84 to 0.36 during the descent and to
0.07-0.20 (often nothing) once the person was curled on the floor. So:
  * high-confidence detections (>= high_score) start and extend tracks; low ones (>= low_score)
    may only extend an existing track (as in ByteTrack), never start one;
  * a track lost while low or going down stays dormant for max_missed_low_s instead of
    max_missed_s, and can be revived near its last box: a fallen person does not walk away;
  * unmatched tracks get a second chance by centre distance relative to their own height,
    because a falling person's box turns from tall to wide within a second.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .base import Detection


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


@dataclass
class Track:
    id: int
    label: str
    box: tuple[float, float, float, float]
    score: float
    first_t: float
    last_t: float
    hits: int = 1
    missed_since: float | None = None
    low_when_lost: bool = False
    low_hits: int = 0
    history: deque = field(default_factory=deque)  # (t, box)
    confirmed: bool = False

    @property
    def h(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def w(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def aspect(self) -> float:
        return self.w / self.h if self.h > 0 else 0.0

    @property
    def missing(self) -> bool:
        return self.missed_since is not None

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "box": [round(v, 1) for v in self.box],
                "score": round(self.score, 3), "age_s": round(self.last_t - self.first_t, 2),
                "missing": self.missing}


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed_s: float = 1.0, history_s: float = 6.0,
                 min_hits: int = 3, center_gate: float = 0.8, high_score: float = 0.45, low_score: float = 0.1,
                 max_missed_low_s: float = 15.0):
        self.iou_threshold = iou_threshold
        self.max_missed_s = max_missed_s
        self.max_missed_low_s = max_missed_low_s
        self.history_s = history_s
        self.min_hits = min_hits
        self.center_gate = center_gate
        self.high_score = high_score
        self.low_score = low_score
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, detections: list[Detection], t: float) -> tuple[list[Track], list[Track]]:
        """Returns (active confirmed tracks, confirmed tracks removed in this step)."""
        high = [d for d in detections if d.score >= self.high_score]
        low = [d for d in detections if self.low_score <= d.score < self.high_score]
        matched, unmatched_high = self._associate(self.tracks, high, t, self.iou_threshold)
        rest = [tr for tr in self.tracks if tr.id not in matched]
        matched2, _ = self._associate(rest, low, t, 0.1, low=True)
        matched |= matched2
        for tr in self.tracks:
            if tr.id not in matched and tr.missed_since is None:
                tr.missed_since = t
                tr.low_when_lost = self._is_low(tr)
        for det in unmatched_high:
            tr = Track(self._next_id, det.label, det.box, det.score, t, t)
            tr.history.append((t, det.box))
            self._next_id += 1
            self.tracks.append(tr)
        removed = [tr for tr in self.tracks if tr.missed_since is not None and
                   t - tr.missed_since > (self.max_missed_low_s if tr.low_when_lost else self.max_missed_s)]
        gone = {tr.id for tr in removed}
        self.tracks = [tr for tr in self.tracks if tr.id not in gone]
        for tr in self.tracks:
            if not tr.confirmed and tr.hits >= self.min_hits:
                tr.confirmed = True
        active = [tr for tr in self.tracks if tr.confirmed and tr.missed_since is None]
        return active, [tr for tr in removed if tr.confirmed]

    def missing(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.confirmed and tr.missed_since is not None]

    def _associate(self, tracks: list[Track], dets: list[Detection], t: float, iou_thr: float, low: bool = False):
        matched: set = set()
        used: set[int] = set()
        pairs = sorted(((iou(tr.box, d.box), i, j) for i, tr in enumerate(tracks) for j, d in enumerate(dets)
                        if tr.label == d.label), reverse=True)
        for score, i, j in pairs:
            if score < iou_thr:
                break
            if tracks[i].id in matched or j in used:
                continue
            self._assign(tracks[i], dets[j], t, low)
            matched.add(tracks[i].id)
            used.add(j)
        for tr in tracks:
            if tr.id in matched:
                continue
            ref = max(tr.h, tr.w, 1.0)
            best, best_d = None, None
            for j, det in enumerate(dets):
                if j in used or det.label != tr.label:
                    continue
                d = _center_dist(tr.box, det.box) / ref
                if d <= self.center_gate and (best_d is None or d < best_d):
                    best, best_d = j, d
            if best is not None:
                self._assign(tr, dets[best], t, low)
                matched.add(tr.id)
                used.add(best)
        return matched, [d for j, d in enumerate(dets) if j not in used]

    def _assign(self, tr: Track, det: Detection, t: float, low: bool) -> None:
        tr.box, tr.score, tr.last_t = det.box, det.score, t
        tr.hits += 1
        tr.low_hits += int(low)
        tr.missed_since = None
        tr.low_when_lost = False
        tr.history.append((t, det.box))
        cut = t - self.history_s
        while tr.history and tr.history[0][0] < cut:
            tr.history.popleft()

    @staticmethod
    def _is_low(tr: Track) -> bool:
        """Lost while wide, much shorter than recently, or moving down fast."""
        if tr.aspect >= 0.8:
            return True
        recent = [(ti, b) for ti, b in tr.history if ti >= tr.last_t - 3.0]
        if not recent:
            return False
        h_max = max(b[3] - b[1] for _, b in recent)
        if h_max > 0 and tr.h <= 0.65 * h_max:
            return True
        tops = [b[1] for ti, b in recent if ti >= tr.last_t - 1.0]
        return bool(tops) and h_max > 0 and (tr.box[1] - min(tops)) >= 0.25 * h_max


def _center_dist(a, b) -> float:
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
