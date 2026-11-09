"""Teleop: the operator's keyboard, which always wins over the agent and the reflexes.

The same keys as ~/pi/teleop.py, sent to the body service as source "teleop" instead of opening the
boards itself (only one program may own them). The first key takes control. Autonomy resumes
teleop_hold_s after the last key (30 s by default), at once on p, or never while locked (l).

  python -m iro teleop          (works over SSH; no Enter key needed)
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

SCENE_KEYS = {
    "1": "hello", "2": "bye", "3": "yes", "4": "no", "5": "think", "6": "answer", "7": "huh", "8": "listen",
    "9": "idle", "q": "happy", "e": "laugh", "r": "cheer", "t": "excited", "y": "ooh", "u": "shy",
    "i": "surprised", "o": "tired", "f": "annoyed", "g": "huff", "h": "sad", "j": "comfort",
    "v": "sleep", "b": "wake",
}
DRIVE_KEYS = {"w": "forward", "s": "back", "a": "left", "d": "right",
              "UP": "forward", "DOWN": "back", "LEFT": "left", "RIGHT": "right"}

HELP = """\
IRO teleop - you are in control while you type; autonomy resumes {hold:.0f} s after your last key
  1-9          hello bye yes no think answer huh listen idle
  q e r t y u i o f g h j   happy laugh cheer excited ooh shy surprised tired annoyed huff sad comfort
  v / b        sleep / wake
  w a s d, arrows   hold to drive; space stops the wheels
  + / -        strength 1-3 ({level})       z / c   drive speed 20-100 ({speed})
  , .          nudge the head left / right   [ ]   rest height -/+ 5 %   n / m   head power -/+ 10 %
  x            STOP everything               p     hand control back to autonomy now
  l            lock control (no timeout)     ?     this help      Ctrl+C   quit (hands control back)
"""


class KeyReader:
    """Single key presses from a terminal, without Enter: termios on Linux (SSH included), msvcrt on Windows."""

    def __enter__(self):
        if os.name == "nt":
            import msvcrt

            self._msvcrt = msvcrt
        else:
            import termios
            import tty

            self._termios = termios
            self._fd = sys.stdin.fileno()
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *exc):
        if os.name != "nt":
            self._termios.tcsetattr(self._fd, self._termios.TCSADRAIN, self._old)

    def read(self) -> str:
        if os.name == "nt":
            ch = self._msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(self._msvcrt.getwch(), "")
            return ch
        import select

        ch = os.read(self._fd, 1).decode(errors="ignore")
        if ch == "\x1b" and select.select([self._fd], [], [], 0.02)[0]:
            seq = os.read(self._fd, 2).decode(errors="ignore")
            return {"[A": "UP", "[B": "DOWN", "[D": "LEFT", "[C": "RIGHT"}.get(seq, "")
        return ch


class Teleop:
    def __init__(self, control_url: str, hold_s: float = 30.0):
        self.url = control_url.rstrip("/")
        self.hold_s = hold_s
        self.level = 2
        self.speed = 45
        self.power = 100
        self.last_drive: tuple[str, float] = ("", 0.0)

    def send(self, action: str, args: dict | None = None) -> dict:
        body = json.dumps({"source": "teleop", "action": action, "args": args or {}}).encode()
        req = urllib.request.Request(self.url + "/cmd", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            return {"ok": False, "reason": f"body service not answering at {self.url}: {getattr(e, 'reason', e)}"}

    def show(self, res: dict) -> None:
        text = res.get("result") if res.get("ok") else f"refused: {res.get('reason')}"
        print(f"\r  {text}".ljust(70), flush=True)

    def drive(self, direction: str) -> dict:
        """First press 600 ms (covers the keyboard's repeat delay), repeats 300 ms: let go and the wheels
        stop within 0.3 s by themselves, as in ~/pi/teleop.py."""
        now = time.monotonic()
        repeat = self.last_drive[0] == direction and now - self.last_drive[1] < 0.5
        self.last_drive = (direction, now)
        s = self.speed
        left, right = {"forward": (s, s), "back": (-s, -s), "left": (round(-0.7 * s), round(0.7 * s)),
                       "right": (round(0.7 * s), round(-0.7 * s))}[direction]
        return self.send("drive", {"left": left, "right": right, "ms": 300 if repeat else 600})

    def handle(self, key: str) -> bool:
        """One key. Returns False to quit."""
        if key in ("\x03", "\x04"):
            return False
        if key in SCENE_KEYS:
            self.show(self.send("scene", {"name": SCENE_KEYS[key], "level": self.level}))
        elif key in DRIVE_KEYS:
            res = self.drive(DRIVE_KEYS[key])
            if not res.get("ok"):
                self.show(res)
        elif key == " ":
            self.show(self.send("drive_stop"))
        elif key in ("x", "X"):
            self.show(self.send("stop"))
        elif key in ("+", "="):
            self.level = min(3, self.level + 1)
            print(f"\r  strength {self.level}".ljust(70), flush=True)
        elif key in ("-", "_"):
            self.level = max(1, self.level - 1)
            print(f"\r  strength {self.level}".ljust(70), flush=True)
        elif key in ("z", "c"):
            self.speed = max(20, min(100, self.speed + (10 if key == "c" else -10)))
            print(f"\r  drive speed {self.speed}".ljust(70), flush=True)
        elif key in (",", "."):
            self.show(self.send("trim", {"direction": -1 if key == "," else 1}))
        elif key in ("[", "]"):
            self.show(self.send("rest", {"delta": -5 if key == "[" else 5}))
        elif key in ("n", "m"):
            self.power = max(30, min(180, self.power + (10 if key == "m" else -10)))
            self.show(self.send("power", {"percent": self.power}))
        elif key == "p":
            self.show(self.send("release"))
        elif key == "l":
            self.show(self.send("lock"))
        elif key == "?":
            print(HELP.format(hold=self.hold_s, level=self.level, speed=self.speed), flush=True)
        return True

    def run(self, keep_control: bool = False) -> None:
        print(HELP.format(hold=self.hold_s, level=self.level, speed=self.speed), flush=True)
        try:
            with KeyReader() as keys:
                while self.handle(keys.read()):
                    pass
        except KeyboardInterrupt:
            pass
        finally:
            self.send("drive_stop")
            if not keep_control:
                self.show(self.send("release"))
