"""The arbiter: teleop > agent > reflex, stop always, sleep, leases, driving, head limits."""
from conftest import Clock, make_cfg

from iro.backend.sim import SimBackend
from iro.body import Body


def make_body(clock, **over):
    backend = SimBackend(echo=False)
    return Body(backend, make_cfg(**over), clock), backend


def test_teleop_takes_control_and_autonomy_resumes_after_the_hold():
    clock = Clock()
    body, _ = make_body(clock)
    assert body.request("agent", "scene", {"name": "happy"})["ok"]
    assert body.request("teleop", "scene", {"name": "yes", "level": 1})["ok"]
    res = body.request("agent", "scene", {"name": "happy"})
    assert not res["ok"] and res["teleop"] and "operator" in res["reason"]
    assert not body.request("reflex", "look", {"direction": "left"})["ok"]
    clock.advance(29)
    assert not body.request("agent", "scene", {"name": "happy"})["ok"]
    clock.advance(1.5)  # 30 s after the last teleop key
    assert body.request("agent", "scene", {"name": "happy"})["ok"]
    assert body.state()["control"] == "autonomous"


def test_release_hands_back_at_once_and_lock_never_times_out():
    clock = Clock()
    body, _ = make_body(clock)
    body.request("teleop", "lock")
    clock.advance(3600)
    assert not body.request("agent", "scene", {"name": "happy"})["ok"]
    assert body.state()["teleop_locked"]
    assert body.request("teleop", "release")["ok"]
    assert body.request("agent", "scene", {"name": "happy"})["ok"]


def test_teleop_takeover_stops_the_wheels():
    clock = Clock()
    body, backend = make_body(clock)
    body.request("teleop", "takeover")
    assert backend.names() == ["drive_stop"]


def test_stop_is_always_allowed():
    clock = Clock()
    body, backend = make_body(clock)
    body.request("teleop", "takeover")
    assert body.request("agent", "stop")["ok"]
    assert body.request("reflex", "stop")["ok"]
    assert backend.names().count("stop") == 2


def test_the_agents_lease_keeps_reflexes_off_its_expression():
    clock = Clock()
    body, _ = make_body(clock)
    assert body.request("agent", "scene", {"name": "comfort", "level": 2})["ok"]  # 3.5 s + 8 s lease
    res = body.request("reflex", "scene", {"name": "happy"})
    assert not res["ok"] and "agent" in res["reason"]
    clock.advance(11.6)
    assert body.request("reflex", "scene", {"name": "happy"})["ok"]


def test_tracking_waits_while_a_scene_moves_the_head():
    clock = Clock()
    body, _ = make_body(clock)
    assert body.request("reflex", "scene", {"name": "happy", "level": 2})["ok"]
    res = body.request("reflex", "head_step", {"direction": 1, "ms": 100})
    assert not res["ok"] and "scene" in res["reason"]
    clock.advance(3.6)
    assert body.request("reflex", "head_step", {"direction": 1, "ms": 100})["ok"]


def test_the_agent_pointing_the_eyes_pauses_tracking():
    clock = Clock()
    body, _ = make_body(clock)
    assert body.request("agent", "look", {"direction": "left"})["ok"]
    assert not body.request("reflex", "look", {"direction": "right"})["ok"]
    clock.advance(8.1)
    assert body.request("reflex", "look", {"direction": "right"})["ok"]


def test_asleep_reflexes_only_wake():
    clock = Clock()
    body, backend = make_body(clock)
    assert body.request("agent", "sleep")["ok"]
    assert body.state()["asleep"]
    clock.advance(20)
    assert body.request("reflex", "scene", {"name": "happy"})["reason"] == "asleep"
    assert body.request("reflex", "look", {"direction": "left"})["reason"] == "asleep"
    assert body.request("reflex", "wake")["ok"]
    assert not body.state()["asleep"]
    assert ("scene", "sleep", 2, "hold") in backend.calls and ("scene", "wake", 2, "hold") in backend.calls


def test_scene_named_sleep_or_wake_sets_the_sleep_state():
    clock = Clock()
    body, _ = make_body(clock)
    body.request("teleop", "scene", {"name": "sleep"})
    assert body.state()["asleep"]
    body.request("teleop", "scene", {"name": "wake"})
    assert not body.state()["asleep"]


def test_agent_driving_is_off_by_default_and_capped_when_allowed():
    clock = Clock()
    body, backend = make_body(clock)
    res = body.request("agent", "drive", {"direction": "forward", "seconds": 0.5})
    assert not res["ok"] and "safety" in res["reason"]
    assert not body.request("reflex", "drive", {"direction": "forward"})["ok"]
    body, backend = make_body(clock, **{"arbiter.allow_agent_drive": True})
    assert body.request("agent", "drive", {"direction": "forward", "seconds": 5})["ok"]
    assert backend.calls[-1] == ("drive", 30, 30, 800)
    assert body.request("teleop", "drive", {"left": 45, "right": 45, "ms": 600})["ok"]
    assert backend.calls[-1] == ("drive", 45, 45, 600)


def test_head_offset_is_clamped_and_turned_back():
    clock = Clock()
    body, backend = make_body(clock, **{"tracking.max_offset_ms": 1400})
    for expected in (500, 1000):
        res = body.request("agent", "head", {"direction": "right", "amount": "large"})
        assert res["ok"] and res["offset_ms"] == expected
    body.request("agent", "head", {"direction": "right", "amount": "large"})
    assert body.head_offset_ms == 1400  # only 400 ms of room were left
    res = body.request("agent", "head", {"direction": "right", "amount": "small"})
    assert not res["ok"] and "as far" in res["reason"]
    assert body.request("agent", "head", {"direction": "center"})["ok"]
    assert backend.calls[-1] == ("head", -55, 1400) and body.head_offset_ms == 0


def test_head_and_look_signs_flip_the_motor_direction_only():
    clock = Clock()
    body, backend = make_body(clock, **{"tracking.head_sign": -1, "tracking.look_sign": -1})
    body.request("reflex", "head_step", {"direction": 1, "ms": 100})
    assert backend.calls[-1] == ("head", -55, 100) and body.head_offset_ms == 100
    body.request("reflex", "look", {"direction": "right"})
    assert backend.calls[-1] == ("look", "left") and body.eyes_dir == "right"


def test_bad_arguments_are_refused_with_a_reason():
    clock = Clock()
    body, backend = make_body(clock)
    res = body.request("agent", "scene", {"name": "moonwalk"})
    assert not res["ok"] and "unknown scene" in res["reason"] and "comfort" in res["reason"]
    assert not body.request("agent", "scene", {"name": "happy", "level": "loud"})["ok"]
    assert not body.request("agent", "trim", {"direction": 1})["ok"]  # teleop only
    assert not body.request("someone", "scene", {"name": "happy"})["ok"]
    assert backend.calls == []


def test_a_backend_failure_is_a_refusal_not_a_crash():
    class Broken(SimBackend):
        def play_scene(self, *a):
            raise OSError("board gone")

    body = Body(Broken(echo=False), make_cfg(), Clock())
    res = body.request("agent", "scene", {"name": "happy"})
    assert not res["ok"] and "board gone" in res["reason"]
