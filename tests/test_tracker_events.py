"""Synthetic box sequences shaped like the demo's measured fall, sit-down and walking."""
import pytest

from edgewatch.events import EventDetector
from edgewatch.perception.base import Detection
from edgewatch.perception.tracker import IoUTracker

FPS = 30.0
CFG = {"descent": {"window_s": 2.0, "min_drop_frac": 0.4, "settle_s": 0.3, "max_wait_s": 1.2, "cooldown_s": 5},
       "low_posture": {"aspect_min": 1.0, "height_frac_max": 0.55, "min_duration_s": 2.0}, "long_lie_s": 30,
       "rose_up": {"height_frac_min": 0.8, "min_duration_s": 1.0}, "presence": {"min_track_age_s": 1.0}}


def lerp(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


def run(seq, scores=None):
    tr, ev = IoUTracker(), EventDetector(CFG)
    events = []
    for i, box in enumerate(seq):
        t = i / FPS
        s = scores[i] if scores else 0.9
        tracks, removed = tr.update([Detection("person", s, box)] if box and s > 0 else [], t)
        events += ev.update(tracks, removed, t, tr.missing())
    return events, tr


def timeline(segments):
    """segments: list of (seconds, box_from, box_to)."""
    seq = []
    for secs, a, b in segments:
        n = round(secs * FPS)
        seq += [lerp(a, b, i / max(n - 1, 1)) for i in range(n)]
    return seq


STAND = (300, 141, 384, 415)        # 84 x 274, the demo's standing box
LYING = (290, 333, 395, 413)        # 105 x 80, curled on the floor
SIT = (330, 275, 430, 415)          # 100 x 140, cross-legged


def test_fall_is_timed_like_the_measurement():
    seq = timeline([(3.0, STAND, STAND), (0.7, STAND, LYING), (4.0, LYING, LYING)])
    events, _ = run(seq)
    d = [e for e in events if e.type == "descent"]
    assert len(d) == 1
    assert d[0].details["duration_s"] == pytest.approx(0.56, abs=0.12)  # 10%..90% of a 0.70 s linear drop
    assert d[0].details["drop_frac"] == pytest.approx((333 - 141) / 274, abs=0.03)
    assert d[0].t == pytest.approx(3.0 + 0.63, abs=0.1)
    assert any(e.type == "low_posture" for e in events)


def test_sit_down_triggers_a_check_but_slower():
    seq = timeline([(3.0, STAND, STAND), (1.3, STAND, SIT), (3.0, SIT, SIT)])
    d = [e for e in run(seq)[0] if e.type == "descent"]
    assert len(d) == 1 and d[0].details["duration_s"] > 0.9


def test_walking_away_is_not_a_descent():
    far = (310, 180, 370, 380)  # smaller as the person walks away over 2.5 s
    events, _ = run(timeline([(3.0, STAND, STAND), (2.5, STAND, far), (1.0, far, far)]))
    assert not [e for e in events if e.type in ("descent", "low_posture")]


def test_rose_up_after_a_long_low_episode():
    seq = timeline([(3.0, STAND, STAND), (0.7, STAND, LYING), (5.0, LYING, LYING), (1.5, LYING, STAND), (2.0, STAND, STAND)])
    types = [e.type for e in run(seq)[0]]
    assert types.index("descent") < types.index("low_posture") < types.index("rose_up")


def test_low_scores_on_the_floor_keep_the_track():
    """The demo's score profile: confident while standing, 0.1-0.2 once curled on the floor."""
    seq = timeline([(3.0, STAND, STAND), (0.7, STAND, LYING), (4.0, LYING, LYING)])
    scores = [0.9] * 90 + [0.8 - 0.6 * i / 20 for i in range(21)] + [0.15 if i % 3 == 0 else 0.0 for i in range(len(seq) - 111)]
    events, tr = run(seq, scores)
    assert [t.id for t in tr.tracks] == [1]
    assert [e.type for e in events].count("descent") == 1


def test_vanishing_mid_fall_still_fires_a_descent():
    """Detector loses the person half-way down and never sees them again."""
    half = (300, 260, 400, 415)
    seq = timeline([(3.0, STAND, STAND), (0.35, STAND, half)]) + [None] * 90
    events, _ = run(seq)
    d = [e for e in events if e.type == "descent"]
    assert len(d) == 1 and d[0].details["lost_during_descent"]
    assert d[0].details["drop_frac"] >= 0.25


def test_track_survives_the_shape_change():
    seq = timeline([(3.0, STAND, STAND), (0.7, STAND, LYING), (1.0, LYING, LYING)])
    _, tr = run(seq)
    assert [t.id for t in tr.tracks] == [1]
