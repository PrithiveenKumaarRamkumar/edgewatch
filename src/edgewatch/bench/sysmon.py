"""Background sampling of a process tree's memory and CPU, plus the Pi's temperature and throttling."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

import psutil


def cpu_temp_c() -> float | None:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        pass
    try:
        temps = psutil.sensors_temperatures()  # type: ignore[attr-defined]
        for entries in temps.values():
            if entries:
                return float(entries[0].current)
    except Exception:
        pass
    return None


def throttled() -> str | None:
    """Raspberry Pi firmware throttling flags (0x0 = never throttled), or None off the Pi."""
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return out.strip().split("=", 1)[-1]
    except Exception:
        return None


class Sampler:
    def __init__(self, pid: int | None = None, interval_s: float = 0.2):
        self.proc = psutil.Process(pid) if pid else psutil.Process()
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.rss: list[float] = []
        self.cpu: list[float] = []
        self.temps: list[float] = []

    def _tree(self):
        try:
            return [self.proc, *self.proc.children(recursive=True)]
        except psutil.Error:
            return [self.proc]

    def _loop(self):
        for p in self._tree():
            try:
                p.cpu_percent(None)
            except psutil.Error:
                pass
        while not self._stop.wait(self.interval_s):
            rss, cpu = 0.0, 0.0
            for p in self._tree():
                try:
                    rss += p.memory_info().rss
                    cpu += p.cpu_percent(None)
                except psutil.Error:
                    pass
            self.rss.append(rss / 1e6)
            self.cpu.append(cpu)
            t = cpu_temp_c()
            if t is not None:
                self.temps.append(t)

    def start(self) -> "Sampler":
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=2)
        n = len(self.rss)
        return {"rss_peak_mb": round(max(self.rss), 1) if n else None,
                "rss_mean_mb": round(sum(self.rss) / n, 1) if n else None,
                "cpu_mean_pct": round(sum(self.cpu) / len(self.cpu), 1) if self.cpu else None,
                "temp_max_c": max(self.temps) if self.temps else None, "throttled": throttled(),
                "samples": n}
