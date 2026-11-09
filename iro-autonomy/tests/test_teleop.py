"""The teleop keys: same map as ~/pi/teleop.py, plus p (hand back) and l (lock)."""
from iro.teleop import Teleop


class Recorder(Teleop):
    def __init__(self):
        super().__init__("http://127.0.0.1:9")
        self.sent = []

    def send(self, action, args=None):
        self.sent.append((action, args or {}))
        return {"ok": True, "result": action}


def test_scene_keys_use_the_current_strength():
    t = Recorder()
    t.handle("q")
    t.handle("+")
    t.handle("j")
    t.handle("v")
    assert t.sent == [("scene", {"name": "happy", "level": 2}), ("scene", {"name": "comfort", "level": 3}),
                      ("scene", {"name": "sleep", "level": 3})]


def test_holding_a_drive_key_sends_short_renewals():
    t = Recorder()
    t.handle("w")
    t.handle("w")
    t.handle("a")
    assert t.sent == [("drive", {"left": 45, "right": 45, "ms": 600}), ("drive", {"left": 45, "right": 45, "ms": 300}),
                      ("drive", {"left": -31, "right": 31, "ms": 600})]  # 70 % of 45
    t.handle("c")
    t.handle("UP")
    assert t.sent[-1] == ("drive", {"left": 55, "right": 55, "ms": 600})


def test_control_keys():
    t = Recorder()
    for key in (" ", "x", "p", "l", ",", "]", "m"):
        t.handle(key)
    assert t.sent == [("drive_stop", {}), ("stop", {}), ("release", {}), ("lock", {}), ("trim", {"direction": -1}),
                      ("rest", {"delta": 5}), ("power", {"percent": 110})]
    assert t.handle("\x03") is False
