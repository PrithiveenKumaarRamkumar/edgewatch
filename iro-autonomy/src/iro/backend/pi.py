"""The real robot: Vaidehi's ~/pi code, imported into the body service's process.

This file was written from the architecture document ("IRO Software Architecture", ~/pi as
installed 2026-11-02), not from the code, which lives on the robot. Everything that depends on the
exact ~/pi signatures is here, and `python -m iro doctor` prints those signatures on the robot so
they can be checked at a glance.

- **Methods whose arguments the document gives are called as documented:**
  - Director.play(name, level, hold), Director.stop()
  - Director.set_head_power(delta) gets a change, not a percent. The real code, checked by `iro doctor` on IRO
    on 2026-11-30, adds it to `head_power`.
  - Eyes.show(name, level, hold, ms), Eyes.look(dir), Eyes.blink()
  - Head.turn(s, ms), Head.lift_to(%)
  - Wheels.drive(l, r, ms), Wheels.stop()
  - Listener(on_heard, on_speech, is_muted)
  - emotion_bank.analyze(text) -> Reading(feeling, scene, level, cue)
- **Constructors are not documented,** so they are filled in by parameter name. A Director that takes
  `parts` and `sound` gets a Parts built the same way, plus a SoundPlayer. Drivers the Director
  already holds are reused, so there is one SoundPlayer and one idle-noise thread.
"""
from __future__ import annotations

import importlib
import inspect
import os
import sys
import time
from pathlib import Path

from . import BackendError

# driver kind -> (module in ~/pi, class), from the folder map of the architecture document
DRIVERS = {
    "eyes": ("eyes.eyes", "Eyes"),
    "wheels": ("wheels.wheels", "Wheels"),
    "head": ("head.head", "Head"),
    "sound": ("speaker.sound_player", "SoundPlayer"),
}
# constructor parameter name -> what to pass
PARAM_KINDS = {
    "eyes": "eyes", "eye": "eyes",
    "wheels": "wheels", "wheel": "wheels",
    "head": "head",
    "sound": "sound", "sounds": "sound", "player": "sound", "sound_player": "sound", "speaker": "sound",
    "sp": "sound", "audio": "sound",
    "parts": "parts",
}


def _find_instance(root, class_name: str, depth: int = 2):
    """An object of class `class_name` reachable from root's attributes (root.x or root.x.y)."""
    seen, frontier = {id(root)}, [root]
    for _ in range(depth):
        nxt = []
        for obj in frontier:
            for value in list(getattr(obj, "__dict__", {}).values()):
                if id(value) in seen or inspect.ismodule(value) or callable(value) and not hasattr(value, "__dict__"):
                    continue
                seen.add(id(value))
                if type(value).__name__ == class_name:
                    return value
                if hasattr(value, "__dict__") and not isinstance(value, type):
                    nxt.append(value)
        frontier = nxt
    return None


class PiBackend:
    name = "pi"

    def __init__(self, cfg: dict):
        b = cfg.get("backend", {})
        self.pi_dir = Path(b.get("pi_dir", "~/pi_prithiveen")).expanduser().resolve()
        self.head_speed = int(b.get("head_speed", 55))
        if not (self.pi_dir / "scenes.py").is_file():
            raise BackendError(f"{self.pi_dir / 'scenes.py'} not found: set backend.pi_dir to the folder with the "
                               f"robot code, ~/pi_prithiveen on IRO")
        if str(self.pi_dir) not in sys.path:
            sys.path.insert(0, str(self.pi_dir))
        # teleop.py and companion.py run from ~/pi ("cd ~/pi && python teleop.py"); sounds and the Vosk
        # model may be found relative to it, so the body service runs from there too
        os.chdir(self.pi_dir)
        self.scenes = importlib.import_module("scenes")
        self._made: dict[str, object] = {}
        self.director = self._build(self.scenes.Director)
        self.eyes = self._driver("eyes")
        self.head = self._driver("head")
        self.wheels = self._driver("wheels")
        self.sound = self._driver("sound")
        self.listener = None
        self._last_busy = 0.0
        # the shared links, looked up once: get_link may scan the USB ports when a board is missing,
        # which must not happen on every GET /state
        self._links: dict = {}
        try:
            esp_link = importlib.import_module("esp_link")
            self._links = {board: esp_link.get_link(board) for board in ("BODY", "EYES")}
        except Exception as e:
            print(f"[iro] esp_link.get_link: {type(e).__name__}: {e}", flush=True)

    # ------------------------------------------------------------ construction
    def _build(self, cls):
        kwargs = {}
        for pname, p in inspect.signature(cls).parameters.items():
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            kind = PARAM_KINDS.get(pname.lower())
            if kind is None:
                if p.default is p.empty:
                    raise BackendError(
                        f"{cls.__module__}.{cls.__name__}() needs {pname!r}, which iro does not know how to make: "
                        f"adapt PiBackend._build in src/iro/backend/pi.py to match how teleop.py builds it")
                continue
            kwargs[pname] = self._make(kind)
        return cls(**kwargs)

    def _make(self, kind: str):
        if kind not in self._made:
            if kind == "parts":
                self._made[kind] = self._build(self.scenes.Parts)
            else:
                module, cls = DRIVERS[kind]
                self._made[kind] = getattr(importlib.import_module(module), cls)()
        return self._made[kind]

    def _driver(self, kind: str):
        """The Director's own driver of this kind if it has one, else a new one (the drivers share the
        USB links through esp_link.get_link, so a second Eyes or Head does not open a second port)."""
        if kind in self._made:
            return self._made[kind]
        found = _find_instance(self.director, DRIVERS[kind][1])
        if found is not None:
            self._made[kind] = found
            return found
        return self._make(kind)

    # ------------------------------------------------------------ the backend calls
    def play_scene(self, name: str, level: int, hold: bool = False) -> None:
        self.director.play(name, level, hold)

    def stop_all(self) -> None:
        self.director.stop()

    def show_expression(self, name: str, level: int, ms: int) -> None:
        self.eyes.show(name.lower(), level, False, ms)

    def look(self, direction: str) -> None:
        self.eyes.look(direction.lower())

    def blink(self) -> None:
        self.eyes.blink()

    def turn_head(self, speed: int, ms: int) -> None:
        self.head.turn(speed, ms)

    def lift_to(self, percent: int) -> None:
        self.head.lift_to(percent)

    def drive(self, left: int, right: int, ms: int) -> None:
        self.wheels.drive(left, right, ms)

    def stop_wheels(self) -> None:
        self.wheels.stop()

    def head_trim(self, direction: int) -> None:
        self.head.turn(direction * self.head_speed, 120)

    def nudge_rest(self, delta: int) -> None:
        self.director.nudge_rest(delta)

    def set_head_power(self, percent: int):
        """iro asks for a head power, 30-180 % of normal. ~/pi's Director.set_head_power(delta) takes a change
        instead: it adds it to Director.head_power and clamps to 30-180 % (teleop.py's n and m keys send -10 and
        +10), as `iro doctor` showed on IRO on 2026-11-30. So send the difference, and return the power the
        Director now has. A Director without a numeric head_power is refused rather than guessed at: sending the
        percent as a change would take the head to 180 %."""
        current = getattr(self.director, "head_power", None)
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            raise BackendError("the Director has no head_power to change: adapt PiBackend.set_head_power in "
                               "src/iro/backend/pi.py to how this ~/pi sets the head's power")
        got = self.director.set_head_power(int(percent) - int(current))
        return got if isinstance(got, (int, float)) and not isinstance(got, bool) else getattr(self.director, "head_power", None)

    def sound_busy(self) -> bool:
        busy = getattr(self.sound, "busy", False)
        return bool(busy() if callable(busy) else busy)

    def muted(self, *_args, **_kwargs) -> bool:
        """True while IRO plays a sound and 0.6 s after it, as companion.py mutes its Listener: the
        microphones would hear IRO itself."""
        if self.sound_busy():
            self._last_busy = time.monotonic()
            return True
        return time.monotonic() - self._last_busy < 0.6

    def start_listener(self, on_text) -> bool:
        try:
            listener_cls = importlib.import_module("mic.listener").Listener
        except Exception as e:  # no Vosk model, no arecord: run without ears
            print(f"[iro] speech off: cannot import mic.listener ({type(e).__name__}: {e})", flush=True)
            return False

        def heard(*args, **kwargs):
            text = next((a for a in args if isinstance(a, str)), None) or kwargs.get("text")
            if text and text.strip():
                on_text(text.strip())

        def speaking(*_args, **_kwargs):
            pass

        self.listener = listener_cls(heard, speaking, self.muted)
        start = getattr(self.listener, "start", None)
        if callable(start):
            try:
                start()
            except RuntimeError:  # a Thread that already started itself in __init__
                pass
        return True

    def analyze_text(self, text: str) -> dict | None:
        try:
            reading = importlib.import_module("mic.emotion_bank").analyze(text)
        except Exception as e:
            print(f"[iro] emotion_bank failed on {text!r}: {type(e).__name__}: {e}", flush=True)
            return None
        if reading is None:
            return None
        keys = ("feeling", "scene", "level", "cue")
        d = {k: reading.get(k) for k in keys} if isinstance(reading, dict) else {k: getattr(reading, k, None) for k in keys}
        return d if d.get("feeling") or d.get("scene") else None

    def status(self) -> dict:
        boards = {}
        for board, link in self._links.items():
            try:
                connected = getattr(link, "connected", None)
                boards[board] = connected() if callable(connected) else connected
            except Exception as e:
                boards[board] = f"{type(e).__name__}: {e}"
        return {"backend": "pi", "pi_dir": str(self.pi_dir), "boards": boards,
                "listener": self.listener is not None}

    def close(self) -> None:
        try:
            self.director.stop()
        except Exception:
            pass
