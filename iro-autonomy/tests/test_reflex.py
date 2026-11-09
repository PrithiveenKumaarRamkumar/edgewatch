"""Reflexes: face tracking, emotion mirroring, greeting, speech, the check-in fallback."""
from conftest import Clock, make_cfg

from iro.backend.sim import SimBackend
from iro.body import Body
from iro.perception import distance_of, side_of
from iro.reflex import Reflex


class FakePerception:
    def __init__(self, faces=None):
        self.faces_ = faces or []

    def faces(self):
        return self.faces_

    def primary(self):
        return self.faces_[0] if self.faces_ else None


def face(x: float, fid: int = 1, emotion: str = "neutral", conf: float = 0.9, for_s: float = 5.0) -> dict:
    return {"id": fid, "x": x, "y": 0.0, "size": 0.2, "side": side_of(x), "distance": distance_of(0.2),
            "emotion": emotion, "confidence": conf, "for_s": for_s}


def make(clock, bridge=None, **over):
    backend = SimBackend(echo=False)
    cfg = make_cfg(**over)
    body = Body(backend, cfg, clock)
    return Reflex(body, cfg, bridge, clock), body, backend


def test_a_centred_face_needs_nothing():
    clock = Clock()
    reflex, _, backend = make(clock)
    reflex.on_perception(FakePerception([face(0.05)]), [])
    assert backend.calls == []


def test_slightly_off_centre_the_eyes_look_and_far_off_the_head_turns():
    clock = Clock()
    reflex, body, backend = make(clock)
    reflex.on_perception(FakePerception([face(0.25)]), [])
    assert backend.calls == [("look", "right")]
    clock.advance(1)
    reflex.on_perception(FakePerception([face(-0.6)]), [])
    assert backend.calls[-2:] == [("look", "left"), ("head", -55, 156)]  # 260 ms x 0.6
    assert body.head_offset_ms == -156


def test_head_steps_wait_for_the_picture_to_settle():
    clock = Clock()
    reflex, _, backend = make(clock)
    reflex.on_perception(FakePerception([face(0.9)]), [])
    clock.advance(0.3)
    reflex.on_perception(FakePerception([face(0.8)]), [])
    assert backend.names().count("head") == 1
    clock.advance(0.5)
    reflex.on_perception(FakePerception([face(0.7)]), [])
    assert backend.names().count("head") == 2


def test_a_lost_face_brings_the_head_and_eyes_back():
    clock = Clock()
    reflex, body, backend = make(clock)
    reflex.on_perception(FakePerception([face(0.9)]), [])
    assert body.head_offset_ms > 0
    clock.advance(3)
    reflex.on_perception(FakePerception([]), [])
    assert body.head_offset_ms > 0  # not yet: lost_recenter_s is 6
    clock.advance(4)
    reflex.on_perception(FakePerception([]), [])
    assert body.head_offset_ms == 0 and body.eyes_dir == "center"
    assert backend.calls[-2:] == [("head", -55, 220), ("look", "center")]


def test_no_tracking_when_switched_off_or_asleep():
    clock = Clock()
    reflex, body, backend = make(clock)
    body.request("agent", "reflexes", {"track_face": False})
    reflex.on_perception(FakePerception([face(0.9)]), [])
    assert "head" not in backend.names() and "look" not in backend.names()


def emotion_event(fid: int, to: str, conf: float) -> dict:
    return {"type": "emotion_change", "t": 5.0, "face": fid, "details": {"from": "neutral", "to": to, "confidence": conf}}


def test_a_settled_emotion_of_the_closest_face_is_mirrored():
    clock = Clock()
    reflex, _, backend = make(clock)
    per = FakePerception([face(0.0, fid=3, emotion="sad")])
    reflex.on_perception(per, [emotion_event(3, "sad", 0.9)])
    assert backend.calls[-1] == ("scene", "comfort", 3, "")
    clock.advance(5)
    reflex.on_perception(per, [emotion_event(3, "sad", 0.9)])
    assert backend.names().count("scene") == 1  # same emotion again within 20 s
    clock.advance(1)
    reflex.on_perception(per, [emotion_event(3, "happy", 0.6)])
    assert backend.calls[-1] == ("scene", "happy", 1, "")


def test_other_faces_neutral_and_unsure_readings_are_not_mirrored():
    clock = Clock()
    reflex, _, backend = make(clock)
    per = FakePerception([face(0.0, fid=1), face(0.5, fid=2)])
    reflex.on_perception(per, [emotion_event(2, "happy", 0.9)])  # not the closest face
    reflex.on_perception(per, [emotion_event(1, "neutral", 0.9)])
    reflex.on_perception(per, [emotion_event(1, "happy", 0.4)])
    assert "scene" not in backend.names()


def test_arrivals_are_greeted_once_in_a_while():
    clock = Clock()
    reflex, _, backend = make(clock)
    per = FakePerception([face(0.0)])
    reflex.on_perception(per, [{"type": "face_entered", "t": 1.0, "face": 1, "details": {}}])
    assert backend.calls[-1] == ("scene", "hello", 1, "")
    clock.advance(60)
    reflex.on_perception(per, [{"type": "face_entered", "t": 61.0, "face": 2, "details": {}}])
    assert backend.names().count("scene") == 1


def test_speech_reacts_at_once_and_only_a_wake_phrase_wakes_a_sleeping_iro():
    clock = Clock()
    reflex, body, backend = make(clock)
    assert reflex.on_speech("I had such a bad day", {"feeling": "sad", "scene": "comfort", "level": 2}) == "comfort"
    clock.advance(1)
    assert reflex.on_speech("what time is it", None) == "ack"
    body.request("agent", "sleep")
    clock.advance(20)
    assert reflex.on_speech("so tired", {"feeling": "body_tired", "scene": "tired", "level": 1}) is None
    assert reflex.on_speech("Hey IRO, wake up!", None) == "wake"
    assert not body.state()["asleep"]


def test_a_checkin_is_comforted_by_reflex_only_when_the_agent_is_unreachable():
    class Bridge:
        ok = True

        def healthy(self):
            return self.ok

    clock = Clock()
    bridge = Bridge()
    reflex, _, backend = make(clock, bridge)
    per = FakePerception([face(0.0, emotion="sad")])
    checkin = {"type": "checkin", "t": 10.0, "face": 1, "details": {"emotion": "sad", "for_s": 10}}
    reflex.on_perception(per, [checkin])
    assert "scene" not in backend.names()
    bridge.ok = False
    clock.advance(5)
    reflex.on_perception(per, [checkin])
    assert backend.calls[-1] == ("scene", "comfort", 2, "")


def test_unknown_scene_names_in_the_config_are_caught():
    clock = Clock()
    try:
        make(clock, **{"reflex.scenes.happy": "moonwalk"})
    except ValueError as e:
        assert "moonwalk" in str(e)
    else:
        raise AssertionError("expected a ValueError")
