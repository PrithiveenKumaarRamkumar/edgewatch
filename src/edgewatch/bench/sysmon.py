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


def arm_mhz() -> float | None:
    """A Raspberry Pi's real ARM clock (`vcgencmd measure_clock arm`) in MHz, or None off the Pi. Unlike the
    governor's figure (psutil.cpu_freq), it drops when the firmware throttles."""
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "measure_clock", "arm"], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip().split("=", 1)[1]) / 1e6
    except Exception:
        return None


def _plugged() -> bool | None:
    try:
        battery = psutil.sensors_battery()
    except Exception:
        return None
    return None if battery is None else bool(battery.power_plugged)


def _mhz() -> float | None:
    try:
        f = psutil.cpu_freq()
    except Exception:  # psutil has no frequency on this machine
        return None
    return float(f.current) if f is not None and f.current else None


def _busy_total(t) -> tuple[float, float]:
    """System CPU times split as psutil.cpu_percent does: (busy, total), guest time being part of user time."""
    d = t._asdict() if hasattr(t, "_asdict") else dict(vars(t))
    total = sum(d.values()) - d.get("guest", 0.0) - d.get("guest_nice", 0.0)
    return total - d.get("idle", 0.0) - d.get("iowait", 0.0), total


class LoopConditions:
    """What the machine did around one timed loop, read just before and just after it (no thread, nothing sampled
    during the loop). `result` after the with block:
      seconds        the wall time of the block
      on_ac          False if on battery at either end, None without a battery sensor
      system_cpu_pct the whole machine's CPU use over the block (100 = every logical core busy)
      own_cpu_pct    this process's share of the machine over the block, so other_cpu_pct = system - own
      cpu_mhz        [before, after], None where psutil has no frequency
      arm_mhz        [before, after], a Pi's real ARM clock (vcgencmd measure_clock arm), None off the Pi
      throttled_before, throttled  `vcgencmd get_throttled` before and after the block (its since-boot bits show an
                     episode that ended inside it), None off the Pi
      temp_c         a Pi's temperature after the block, None where unreadable"""

    def __init__(self, proc=None, clock=time.perf_counter):
        self.proc = proc or psutil.Process()
        self.clock = clock
        self.result: dict | None = None

    def _own(self) -> float:
        t = self.proc.cpu_times()
        return t.user + t.system

    def __enter__(self) -> "LoopConditions":
        self._ac, self._mhz, self._arm, self._throttled = _plugged(), _mhz(), arm_mhz(), throttled()
        self._sys, self._own0, self._t0 = psutil.cpu_times(), self._own(), self.clock()
        return self

    def __exit__(self, *exc) -> bool:
        t1, sys1, own1 = self.clock(), psutil.cpu_times(), self._own()
        (b0, n0), (b1, n1) = _busy_total(self._sys), _busy_total(sys1)
        total = n1 - n0
        system = own = None
        if total > 0:
            system = round(min(max(100.0 * (b1 - b0) / total, 0.0), 100.0), 1)
            own = round(min(max(100.0 * (own1 - self._own0) / total, 0.0), 100.0), 1)
        ac, mhz, arm = (self._ac, _plugged()), (self._mhz, _mhz()), (self._arm, arm_mhz())
        self.result = {"seconds": round(t1 - self._t0, 3),
                       "on_ac": False if False in ac else (True if True in ac else None),
                       "system_cpu_pct": system, "own_cpu_pct": own,
                       "other_cpu_pct": None if system is None else round(max(system - own, 0.0), 1),
                       "cpu_mhz": [round(m) for m in mhz] if None not in mhz else None,
                       "arm_mhz": [round(m) for m in arm] if None not in arm else None,
                       "temp_c": cpu_temp_c(), "throttled_before": self._throttled, "throttled": throttled()}
        return False


class Sampler:
    """children=False samples the one process only: listing a process tree walks every process on the machine."""

    def __init__(self, pid: int | None = None, interval_s: float = 0.2, children: bool = True):
        self.proc = psutil.Process(pid) if pid else psutil.Process()
        self.interval_s = float(interval_s)
        self.children = bool(children)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.rss: list[float] = []
        self.cpu: list[float] = []
        self.temps: list[float] = []

    def _tree(self):
        if not self.children:
            return [self.proc]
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
