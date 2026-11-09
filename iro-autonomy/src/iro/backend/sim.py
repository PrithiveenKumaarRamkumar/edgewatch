"""A backend that only records and prints what it would do: for laptops, demos and tests."""
from __future__ import annotations

import threading
import time


class SimBackend:
    name = "sim"

    def __init__(self, cfg: dict | None = None, echo: bool = True):
        self.echo = echo
        self.calls: list[tuple] = []
        self._lock = threading.Lock()

    def _log(self, *call) -> None:
        with self._lock:
            self.calls.append(call)
        if self.echo:
            print(f"[sim {time.strftime('%H:%M:%S')}] " + " ".join(str(c) for c in call), flush=True)

    def names(self) -> list[str]:
        """The call names so far, e.g. ['scene', 'look', 'head']."""
        with self._lock:
            return [c[0] for c in self.calls]

    def play_scene(self, name: str, level: int, hold: bool = False) -> None:
        self._log("scene", name, level, "hold" if hold else "")

    def stop_all(self) -> None:
        self._log("stop")

    def show_expression(self, name: str, level: int, ms: int) -> None:
        self._log("expression", name, level, ms)

    def look(self, direction: str) -> None:
        self._log("look", direction)

    def blink(self) -> None:
        self._log("blink")

    def turn_head(self, speed: int, ms: int) -> None:
        self._log("head", speed, ms)

    def lift_to(self, percent: int) -> None:
        self._log("lift", percent)

    def drive(self, left: int, right: int, ms: int) -> None:
        self._log("drive", left, right, ms)

    def stop_wheels(self) -> None:
        self._log("drive_stop")

    def head_trim(self, direction: int) -> None:
        self._log("trim", direction)

    def nudge_rest(self, delta: int) -> None:
        self._log("rest", delta)

    def set_head_power(self, percent: int) -> None:
        self._log("power", percent)

    def sound_busy(self) -> bool:
        return False

    def muted(self) -> bool:
        return False

    def start_listener(self, on_text) -> bool:
        return False  # no microphone: use `python -m iro say "..."` or POST /hear

    def analyze_text(self, text: str) -> dict | None:
        return None

    def status(self) -> dict:
        return {"backend": "sim", "calls": len(self.calls)}

    def close(self) -> None:
        self._log("close")
