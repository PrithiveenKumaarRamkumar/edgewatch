"""The body: the one place that moves IRO, and the rules for who may move it.

Four sources ask for actions: teleop (an operator at the keyboard), agent (ZeroClaw through MCP),
decider (Laya choosing a scene, decider.py) and reflex (the fast local loop). Body.request() decides:

  stop        always allowed, from anyone: every motor, sound and scene stops
  teleop      always wins. Any teleop action takes control; autonomy stays out until teleop_hold_s
              after the operator's last key, or until they hand it back (release). lock keeps
              control with no timeout.
  agent       refused while teleop is in control. Its scenes take a lease (scene length +
              agent_lease_s) during which reflexes do not overwrite its expression; when it points
              the eyes or head, face tracking pauses for agent_lease_s. It cannot drive unless
              arbiter.allow_agent_drive is on (keep it off until IRO has safety sensors).
  decider     scenes only. Refused while teleop is in control, during the agent's lease and while
              IRO is asleep. Its scene keeps reflexes off IRO's expression while it plays.
  reflex      refused while teleop is in control, during the agent's lease (expressions), while a
              scene moves the head or the agent points it (tracking), while the decider's scene
              plays (expressions), and while IRO is asleep (everything but wake).

Head tracking keeps its own dead-reckoned head offset (ms of turning, + = toward the right of the
camera picture), clamped to max_offset_ms each side, and can turn back by the same amount. Like the
Director's Axis, it is an estimate: there is no head position sensor.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from .catalog import EXPRESSIONS, HOLD_SCENES, SCENES, scene_seconds

SOURCES = ("teleop", "agent", "decider", "reflex")
EXPRESSIVE = frozenset({"scene", "expression", "sleep", "wake"})
TRACKING = frozenset({"look", "head_step", "head", "recenter"})
TELEOP_ONLY = frozenset({"takeover", "release", "lock", "trim", "rest", "power", "drive_stop"})
HEAD_AMOUNT_MS = {"small": 150, "medium": 300, "large": 500}
DRIVE_DIRECTIONS = {"forward": (1.0, 1.0), "back": (-1.0, -1.0), "backward": (-1.0, -1.0),
                    "left": (-0.7, 0.7), "right": (0.7, -0.7)}


class BadArgs(ValueError):
    pass


def _ok(text: str, **data) -> dict:
    return {"ok": True, "result": text, **data}


def _refuse(reason: str, **data) -> dict:
    return {"ok": False, "reason": reason, **data}


def _level(args: dict, default: int = 2) -> int:
    try:
        return max(1, min(3, int(args.get("level", default))))
    except (TypeError, ValueError):
        raise BadArgs("level must be 1, 2 or 3") from None


def _num(args: dict, key: str, default=None, lo=None, hi=None, kind=float):
    value = args.get(key, default)
    if value is None:
        raise BadArgs(f"{key} is required")
    try:
        value = kind(value)
    except (TypeError, ValueError):
        raise BadArgs(f"{key} must be a number") from None
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return value


class Body:
    def __init__(self, backend, cfg: dict, clock=time.monotonic):
        self.backend = backend
        self.clock = clock
        a, t, r = cfg["arbiter"], cfg["tracking"], cfg["reflex"]
        self.teleop_hold_s = float(a["teleop_hold_s"])
        self.agent_lease_s = float(a["agent_lease_s"])
        self.allow_agent_drive = bool(a["allow_agent_drive"])
        self.agent_drive_max_speed = int(a["agent_drive_max_speed"])
        self.agent_drive_max_ms = int(a["agent_drive_max_ms"])
        self.teleop_drive_max_ms = int(a["teleop_drive_max_ms"])
        self.head_speed = int(cfg["backend"].get("head_speed", 55))
        self.max_offset_ms = int(t["max_offset_ms"])
        self.head_sign = 1 if int(t["head_sign"]) >= 0 else -1
        self.look_sign = 1 if int(t["look_sign"]) >= 0 else -1
        self.lock = threading.RLock()
        # control
        self.mode = "auto"              # auto | teleop
        self.teleop_locked = False
        self.teleop_until = 0.0
        self.agent_lease_until = 0.0
        self.decider_until = 0.0         # the decider's scene is playing
        self.scene_busy_until = 0.0
        self.tracking_hold_until = 0.0   # the agent pointed the eyes or head somewhere on purpose
        self.asleep = False
        # what the reflexes may do (the agent and teleop can switch them)
        self.track = bool(t["enabled"])
        self.mirror = bool(r["mirror"])
        # state
        self.head_offset_ms = 0
        self.eyes_dir = "center"
        self.current: dict | None = None
        self.history: deque = deque(maxlen=40)

    # ------------------------------------------------------------ control
    def teleop_active(self, now: float | None = None) -> bool:
        with self.lock:
            if self.mode != "teleop":
                return False
            now = self.clock() if now is None else now
            if self.teleop_locked or now < self.teleop_until:
                return True
            self.mode = "auto"
            self._note(now, "teleop", "timeout", True, "operator idle: autonomy resumed")
            return False

    def request(self, source: str, action: str, args: dict | None = None) -> dict:
        args = args or {}
        with self.lock:
            now = self.clock()
            try:
                res = self._request(source, action, args, now)
            except BadArgs as e:
                res = _refuse(str(e))
            except Exception as e:  # a backend failure must not take the service down
                res = _refuse(f"backend error: {type(e).__name__}: {e}")
            self._note(now, source, action, res["ok"], res.get("result") or res.get("reason", ""))
            return res

    def _request(self, source: str, action: str, args: dict, now: float) -> dict:
        if source not in SOURCES:
            raise BadArgs(f"unknown source {source!r}")
        if action == "stop":
            self.backend.stop_all()
            self.agent_lease_until = self.decider_until = self.scene_busy_until = self.tracking_hold_until = 0.0
            self.current = None
            return _ok("stopped everything")
        if source == "teleop":
            if action == "release":
                was = self.mode
                self.mode, self.teleop_locked = "auto", False
                return _ok("autonomy resumed" if was == "teleop" else "autonomy was already in control")
            self._takeover(now)
            if action == "takeover":
                return _ok("teleop in control")
            if action == "lock":
                self.teleop_locked = True
                return _ok("teleop locked in control until release")
        else:
            if self.teleop_active(now):
                left = "until released" if self.teleop_locked else f"for {self.teleop_until - now:.0f} s more"
                return _refuse(f"teleop override: an operator is in control {left}; do not retry now",
                               teleop=True)
            if action in TELEOP_ONLY:
                return _refuse(f"{action} is for teleop only")
            if source == "decider":
                if action != "scene":
                    return _refuse("the decider only plays scenes")
                if self.asleep:
                    return _refuse("asleep")
                if now < self.agent_lease_until:
                    return _refuse("the agent's expression is still playing")
            if source == "reflex":
                if self.asleep and action != "wake":
                    return _refuse("asleep")
                if action in EXPRESSIVE and now < self.agent_lease_until:
                    return _refuse("the agent's expression is still playing")
                if action in EXPRESSIVE and now < self.decider_until:
                    return _refuse("the decider's scene is still playing")
                if action in TRACKING and now < self.scene_busy_until:
                    return _refuse("a scene is moving the head")
                if action in TRACKING and now < self.tracking_hold_until:
                    return _refuse("the agent is pointing the eyes or head")
        handler = getattr(self, f"_do_{action}", None)
        if handler is None:
            raise BadArgs(f"unknown action {action!r}")
        return handler(source, args, now)

    def _takeover(self, now: float) -> None:
        if self.mode != "teleop":
            self.mode = "teleop"
            self.agent_lease_until = 0.0
            self.backend.stop_wheels()  # whatever autonomy was doing with the wheels ends here
            self._note(now, "teleop", "takeover", True, "operator took control")
        self.teleop_until = now + self.teleop_hold_s

    def _note(self, now: float, source: str, action: str, ok: bool, text: str) -> None:
        self.history.append({"t": round(now, 2), "wall": round(time.time(), 2), "source": source,
                             "action": action, "ok": ok, "text": text})

    def _lease(self, source: str, now: float, seconds: float) -> None:
        if source == "agent":
            self.agent_lease_until = max(self.agent_lease_until, now + seconds + self.agent_lease_s)
        elif source == "decider":
            self.decider_until = max(self.decider_until, now + seconds)

    # ------------------------------------------------------------ expressive actions
    def _do_scene(self, source: str, args: dict, now: float) -> dict:
        name = str(args.get("name", "")).strip().lower()
        if name not in SCENES:
            raise BadArgs(f"unknown scene {name!r}; scenes: {', '.join(SCENES)}")
        if name == "sleep":
            return self._do_sleep(source, args, now)
        if name == "wake":
            return self._do_wake(source, args, now)
        level = _level(args)
        self.backend.play_scene(name, level, name in HOLD_SCENES)
        seconds = scene_seconds(name, level)
        self.scene_busy_until = now + seconds
        self._lease(source, now, seconds)
        if source != "reflex":
            self.asleep = False  # any other scene replaces the sleep scene
        self.current = {"scene": name, "level": level, "source": source, "t": now}
        return _ok(f"playing {name} at level {level}")

    def _do_expression(self, source: str, args: dict, now: float) -> dict:
        name = str(args.get("name", "")).strip().upper()
        if name not in EXPRESSIONS:
            raise BadArgs(f"unknown expression {name!r}; expressions: {', '.join(e.lower() for e in EXPRESSIONS)}")
        level = _level(args)
        seconds = _num(args, "seconds", 3.0, 0.5, 10.0)
        self.backend.show_expression(name, level, int(seconds * 1000))
        self._lease(source, now, seconds)
        self.current = {"expression": name.lower(), "level": level, "source": source, "t": now}
        return _ok(f"showing {name.lower()} eyes for {seconds:.1f} s")

    def _do_sleep(self, source: str, args: dict, now: float) -> dict:
        self._recenter()
        self.backend.play_scene("sleep", 2, True)
        self.asleep = True
        self.scene_busy_until = now + scene_seconds("sleep", 2)
        self._lease(source, now, scene_seconds("sleep", 2))
        self.current = {"scene": "sleep", "level": 2, "source": source, "t": now}
        return _ok("IRO is asleep")

    def _do_wake(self, source: str, args: dict, now: float) -> dict:
        self.backend.play_scene("wake", 2, True)
        self.asleep = False
        self.scene_busy_until = now + scene_seconds("wake", 2)
        self._lease(source, now, scene_seconds("wake", 2))
        self.current = {"scene": "wake", "level": 2, "source": source, "t": now}
        return _ok("IRO is awake")

    # ------------------------------------------------------------ looking and the head
    def _do_look(self, source: str, args: dict, now: float) -> dict:
        direction = str(args.get("direction", "")).lower()
        if direction not in ("left", "right", "center", "centre"):
            raise BadArgs("direction must be left, right or center")
        direction = "center" if direction == "centre" else direction
        motor = direction
        if self.look_sign < 0 and direction != "center":
            motor = "left" if direction == "right" else "right"
        self.backend.look(motor)
        self.eyes_dir = direction
        if source == "agent":
            self.tracking_hold_until = now + self.agent_lease_s
        return _ok(f"eyes look {direction}")

    def _step(self, direction: int, ms: int) -> int:
        """Turn the head toward `direction` (+1 = right of the camera picture) for up to ms, within
        the offset limits. Returns the ms actually turned (0 at the limit)."""
        room = self.max_offset_ms - self.head_offset_ms if direction > 0 else self.max_offset_ms + self.head_offset_ms
        ms = int(min(ms, room))
        if ms <= 0:
            return 0
        self.backend.turn_head(direction * self.head_sign * self.head_speed, ms)
        self.head_offset_ms += direction * ms
        return ms

    def _recenter(self) -> int:
        off = self.head_offset_ms
        if off:
            self.backend.turn_head((-1 if off > 0 else 1) * self.head_sign * self.head_speed, abs(off))
            self.head_offset_ms = 0
        return abs(off)

    def _do_head_step(self, source: str, args: dict, now: float) -> dict:
        direction = 1 if _num(args, "direction", kind=int) > 0 else -1
        ms = self._step(direction, int(_num(args, "ms", 120, 20, 1500, int)))
        if ms == 0:
            return _refuse("the head is at its turning limit", offset_ms=self.head_offset_ms)
        return _ok(f"head turned {'right' if direction > 0 else 'left'} {ms} ms", offset_ms=self.head_offset_ms)

    def _do_head(self, source: str, args: dict, now: float) -> dict:
        """The agent's head turn: left / right by a small, medium or large amount, or back to centre."""
        direction = str(args.get("direction", "")).lower()
        if direction in ("center", "centre"):
            ms = self._recenter()
            if source == "agent":
                self.tracking_hold_until = now + ms / 1000 + self.agent_lease_s
            return _ok(f"head back to centre ({ms} ms)", offset_ms=0)
        if direction not in ("left", "right"):
            raise BadArgs("direction must be left, right or center")
        amount = str(args.get("amount", "medium")).lower()
        if amount not in HEAD_AMOUNT_MS:
            raise BadArgs("amount must be small, medium or large")
        ms = self._step(1 if direction == "right" else -1, HEAD_AMOUNT_MS[amount])
        if ms == 0:
            return _refuse(f"the head is already turned as far {direction} as it goes", offset_ms=self.head_offset_ms)
        if source == "agent":
            self.tracking_hold_until = now + ms / 1000 + self.agent_lease_s
        return _ok(f"head turned {direction} ({amount})", offset_ms=self.head_offset_ms)

    def _do_recenter(self, source: str, args: dict, now: float) -> dict:
        ms = self._recenter()
        return _ok(f"head back to centre ({ms} ms)", offset_ms=0)

    def _do_height(self, source: str, args: dict, now: float) -> dict:
        percent = int(_num(args, "percent", lo=10, hi=100, kind=int))
        self.backend.lift_to(percent)
        return _ok(f"head height {percent} %")

    # ------------------------------------------------------------ wheels
    def _do_drive(self, source: str, args: dict, now: float) -> dict:
        if source == "agent":
            if not self.allow_agent_drive:
                return _refuse("driving is turned off for the agent until IRO has safety sensors "
                               "(arbiter.allow_agent_drive)")
            direction = str(args.get("direction", "")).lower()
            if direction not in DRIVE_DIRECTIONS:
                raise BadArgs("direction must be forward, back, left or right")
            ms = int(_num(args, "seconds", 0.5, 0.1, self.agent_drive_max_ms / 1000) * 1000)
            fl, fr = DRIVE_DIRECTIONS[direction]
            speed = self.agent_drive_max_speed
            self.backend.drive(round(fl * speed), round(fr * speed), ms)
            return _ok(f"drove {direction} for {ms} ms at {speed}")
        if source == "reflex":
            return _refuse("reflexes do not drive")
        left = int(_num(args, "left", lo=-100, hi=100, kind=int))
        right = int(_num(args, "right", lo=-100, hi=100, kind=int))
        ms = int(_num(args, "ms", 600, 50, self.teleop_drive_max_ms, int))
        self.backend.drive(left, right, ms)
        return _ok(f"drive {left},{right} for {ms} ms")

    def _do_drive_stop(self, source: str, args: dict, now: float) -> dict:
        self.backend.stop_wheels()
        return _ok("wheels stopped")

    # ------------------------------------------------------------ settings
    def _do_reflexes(self, source: str, args: dict, now: float) -> dict:
        if "track_face" in args:
            self.track = bool(args["track_face"])
        if "mirror_emotions" in args:
            self.mirror = bool(args["mirror_emotions"])
        if not self.track:
            self._recenter()
        return _ok(f"face tracking {'on' if self.track else 'off'}, emotion mirroring {'on' if self.mirror else 'off'}")

    def _do_trim(self, source: str, args: dict, now: float) -> dict:
        direction = 1 if _num(args, "direction", kind=int) > 0 else -1
        self.backend.head_trim(direction)
        return _ok(f"head nudged {'right' if direction > 0 else 'left'}")

    def _do_rest(self, source: str, args: dict, now: float) -> dict:
        delta = int(_num(args, "delta", kind=int))
        self.backend.nudge_rest(delta)
        return _ok(f"rest height {delta:+d}")

    def _do_power(self, source: str, args: dict, now: float) -> dict:
        percent = int(_num(args, "percent", lo=30, hi=180, kind=int))
        got = self.backend.set_head_power(percent)  # the pi backend returns what the Director now has
        return _ok(f"head power {got if got is not None else percent} %")

    def shutdown(self) -> None:
        """Service exit: everything stops and the head turns back from where tracking left it (the
        Director only undoes its own moves)."""
        with self.lock:
            for step in (self.backend.stop_all, self._recenter):
                try:
                    step()
                except Exception as e:
                    print(f"[iro] shutdown: {type(e).__name__}: {e}", flush=True)
            self.current = None

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        with self.lock:
            now = self.clock()
            teleop = self.teleop_active(now)
            cur = dict(self.current) if self.current else None
            if cur:
                cur["ago_s"] = round(now - cur.pop("t"), 1)
            return {
                "control": "teleop" if teleop else "autonomous",
                "teleop_locked": teleop and self.teleop_locked,
                "teleop_remaining_s": round(max(0.0, self.teleop_until - now), 1) if teleop and not self.teleop_locked else None,
                "asleep": self.asleep,
                "track_face": self.track,
                "mirror_emotions": self.mirror,
                "current": cur,
                "scene_busy": now < self.scene_busy_until,
                "agent_lease_s": round(max(0.0, self.agent_lease_until - now), 1),
                "head_offset_ms": self.head_offset_ms,
                "eyes": self.eyes_dir,
                "agent_can_drive": self.allow_agent_drive,
                "recent": list(self.history)[-8:],
            }
