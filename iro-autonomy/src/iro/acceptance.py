"""python -m iro acceptance: a short, timed run on the robot, with a temperature guard.

It starts the systemd user units (unless --no-start), polls edgewatch's /state, reads the sensors, and stops
the units it started when the run ends, however it ends. At --max-temp it stops them early.
The Pi 5 has no cooler yet, so the runs are short (spec D16, D17).

How it avoids leaving units running:
- a try/finally stops what the run started, on a normal end, the guard, an error, Ctrl+C, SIGTERM, SIGHUP
  and /state going away; the stops are checked with `is-active`, retried once, and a failure is reported;
- SIGINT, SIGTERM and SIGHUP are ignored while the stops run, and `systemctl stop` runs in its own session,
  so a second Ctrl+C cannot cut a stop short;
- a systemd timer (the backstop) stops the units anyway if this process is killed outright (SIGKILL, power
  loss of the shell): it is armed before the start and cancelled at the end.

Nothing here touches /proc, /sys or the network at import time: only the real IO object's methods do, so
the module imports and its tests run on Windows.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_UNITS = ["iro-perception", "iro-body"]
WATCHED = ["iro-perception", "iro-body", "iro-agent"]  # iro-body Wants iro-perception: all are checked
STATE_WAIT_S = 90.0
SENSOR_EVERY_S = 1.0
IDENTITY_EVERY_S = 5.0  # how often a unit's pid and restart count are looked up
MAX_MISSES = 5  # /state not answering this many polls in a row ends the run
MAX_UNREADABLE = 3  # temperature unreadable this many times in a row counts as the guard
BACKSTOP_SLACK_S = 120

# Criteria (spec D16)
FPS_TOLERANCE = 0.10
FRAME_AGE_P95_MAX = 0.2
PERSON_AGE_MAX = 1.0
FRAMES_LOST_MAX = 0

RC_PASS, RC_FAIL, RC_GUARD, RC_ERROR = 0, 1, 2, 3
_POSIX = os.name == "posix"

THROTTLE_BITS = {
    0: "under-voltage", 1: "ARM frequency capped", 2: "throttled", 3: "soft temperature limit",
    16: "under-voltage has occurred", 17: "ARM frequency capping has occurred", 18: "throttling has occurred",
    19: "soft temperature limit has occurred",
}


class Terminated(BaseException):
    """Raised by the SIGTERM and SIGHUP handlers, so that the cleanup in run() happens."""


# ---------------------------------------------------------------- pure parsers (tested on captured text)

def parse_proc_stat(text: str) -> int | None:
    """utime + stime in clock ticks. The command name sits in parentheses and may hold spaces and ')'."""
    try:
        rest = text[text.rindex(")") + 2:].split()  # starts at field 3 (state); utime is field 14
        return int(rest[11]) + int(rest[12])
    except (ValueError, IndexError):
        return None


def parse_status(text: str) -> dict:
    """VmHWM and VmRSS of /proc/<pid>/status, in kB."""
    out = {}
    for line in text.splitlines():
        k, _, v = line.partition(":")
        if k in ("VmHWM", "VmRSS") and v.split():
            try:
                out[k] = int(v.split()[0])
            except ValueError:
                pass
    return out


def parse_cpu_stat(text: str) -> float | None:
    """usage_usec of a cgroup's cpu.stat, in seconds."""
    for line in text.splitlines():
        k, _, v = line.partition(" ")
        if k == "usage_usec":
            try:
                return int(v) / 1e6
            except ValueError:
                return None
    return None


def parse_memory_peak(text: str) -> int | None:
    """memory.peak of a cgroup, in bytes (absent before kernel 5.19)."""
    try:
        return int(text.strip())
    except ValueError:
        return None


def parse_show(text: str) -> dict:
    """`systemctl show -p A -p B ...` output: KEY=VALUE lines."""
    out = {}
    for line in text.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def parse_throttled(text: str) -> int | None:
    """`throttled=0x50000`"""
    try:
        return int(text.strip().split("=")[1], 16)
    except (ValueError, IndexError):
        return None


def decode_throttle(value: int | None) -> list[str]:
    if value is None:
        return []
    return [name for bit, name in THROTTLE_BITS.items() if value & (1 << bit)]


# ---------------------------------------------------------------- the robot's side

class RealIO:
    """/state over HTTP, /sys, vcgencmd, /proc, cgroups, `systemctl --user` and `systemd-run --user`."""

    def __init__(self, perception_url: str, control_url: str | None = None):
        self.url = perception_url.rstrip("/")
        self.control_url = control_url.rstrip("/") if control_url else None

    def now(self) -> float:
        import time

        return time.monotonic()

    def sleep(self, s: float) -> None:
        import time

        time.sleep(s)

    @staticmethod
    def _json(url: str) -> dict | None:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                data = json.loads(r.read())
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, http.client.HTTPException):
            return None

    def get_state(self) -> dict | None:
        return self._json(self.url + "/state")

    def control_state(self) -> dict | None:
        return self._json(self.control_url + "/state") if self.control_url else None

    @staticmethod
    def _vcgencmd(*args: str) -> str | None:
        if not shutil.which("vcgencmd"):
            return None
        try:
            return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, errors="replace",
                                  timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return None

    def read_sensors(self) -> dict:
        def num(path: str) -> float | None:
            try:
                return float(Path(path).read_text().strip())
            except (OSError, ValueError):
                return None

        temp = num("/sys/class/thermal/thermal_zone0/temp")  # first: the guard needs it before anything slow
        clock = num("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        out = self._vcgencmd("get_throttled")
        return {"temp_c": None if temp is None else temp / 1000.0, "clock_khz": clock,
                "throttled": parse_throttled(out) if out else None}

    def ext5v(self) -> str | None:
        out = self._vcgencmd("pmic_read_adc", "EXT5V_V")
        return out.strip() if out and out.strip() else None

    def _run(self, argv: list[str], timeout: float) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout,
                               start_new_session=_POSIX)  # a Ctrl+C in our terminal does not reach it
            return p.returncode, (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as e:
            return 1, str(e)

    def systemctl(self, *args: str) -> tuple[int, str]:
        timeout = 5 if args and args[0] in ("show", "is-active") else 60
        return self._run(["systemctl", "--user", *args], timeout)

    def systemd_run(self, *args: str) -> tuple[int, str]:
        if not shutil.which("systemd-run"):
            return 127, "systemd-run not found"
        return self._run(["systemd-run", "--user", *args], 10)

    def proc(self, pid: int) -> dict | None:
        try:
            status = parse_status(Path(f"/proc/{pid}/status").read_text(errors="replace"))
            ticks = parse_proc_stat(Path(f"/proc/{pid}/stat").read_text(errors="replace"))
            if ticks is None or "VmHWM" not in status or "VmRSS" not in status:
                return None
            return {"hwm_kb": status["VmHWM"], "rss_kb": status["VmRSS"], "cpu_s": ticks / os.sysconf("SC_CLK_TCK")}
        except (OSError, ValueError):
            return None

    def cgroup(self, path: str) -> dict | None:
        """CPU and memory of a whole unit (its main process and the children, e.g. Laya's worker)."""
        base = Path("/sys/fs/cgroup") / path.lstrip("/")
        try:
            cpu = parse_cpu_stat((base / "cpu.stat").read_text(errors="replace"))
        except OSError:
            return None
        if cpu is None:
            return None
        peak = None
        try:
            peak = parse_memory_peak((base / "memory.peak").read_text(errors="replace"))
        except OSError:
            pass
        rss = 0
        try:
            for pid in (base / "cgroup.procs").read_text().split():
                try:
                    rss += parse_status(Path(f"/proc/{pid}/status").read_text(errors="replace")).get("VmRSS", 0)
                except OSError:
                    pass  # exited meanwhile
        except OSError:
            pass
        return {"cpu_s": cpu, "peak_kb": None if peak is None else peak // 1024, "rss_kb": rss}


# ---------------------------------------------------------------- scoring

def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _nums(samples: list[dict], key: str) -> list[float]:
    return [s[key] for s in samples if isinstance(s.get(key), (int, float))]


def _delta(samples: list[dict], key: str) -> float | None:
    vals = _nums(samples, key)
    return vals[-1] - vals[0] if len(vals) >= 2 else None


def _backwards(values: list[float]) -> int:
    return sum(1 for a, b in zip(values, values[1:]) if b < a)


def evaluate(samples: list[dict], sensors: list[dict], target_fps: float) -> dict:
    """Score the samples given (the caller drops the warm-up). Samples are /state dicts; sensors are
    {"t", "temp_c", "clock_khz", "throttled", "procs": {unit: {"cpu_s", "peak_kb", "mem_basis", "scope", ...}}}."""
    m: dict = {"samples": len(samples), "sensor_readings": len(sensors), "target_fps": target_fps}

    wall = _nums(samples, "now_wall")
    d_frames, d_wall = _delta(samples, "frames"), (wall[-1] - wall[0]) if len(wall) >= 2 else None
    m["fps"] = d_frames / d_wall if d_frames is not None and d_wall else None

    ages = [s["now_wall"] - s["frame_wall"] for s in samples
            if isinstance(s.get("now_wall"), (int, float)) and isinstance(s.get("frame_wall"), (int, float))]
    m["frame_age_p50"], m["frame_age_p95"] = _percentile(ages, 50), _percentile(ages, 95)
    m["frame_age_max"] = max(ages) if ages else None

    persons = [s["person"] for s in samples if isinstance(s.get("person"), dict)]
    p_ages = [p["age_s"] for p in persons if isinstance(p.get("age_s"), (int, float))]
    m["person_age_max"], m["person_age_p95"] = (max(p_ages) if p_ages else None), _percentile(p_ages, 95)
    m["person_error_polls"] = sum(1 for p in persons if p.get("error"))  # polls that saw an error, not errors
    m["person_calls"] = _delta(persons, "calls")

    m["dropped"], m["capped"], m["late"] = _delta(samples, "dropped"), _delta(samples, "capped"), _delta(samples, "late")
    # "no frames lost": a video file counts them in `dropped`, a live camera in `late` (edgewatch /state)
    sources = [s.get("source") for s in samples if isinstance(s.get("source"), str)]
    if m["late"] is not None:
        m["frames_lost"], m["frames_lost_counter"] = m["late"], "late"
    elif sources and not sources[-1].startswith("file:"):
        m["frames_lost"], m["frames_lost_counter"] = None, "late (not published: camera.fps unset?)"
    else:
        m["frames_lost"], m["frames_lost_counter"] = m["dropped"], "dropped"

    temps = [r["temp_c"] for r in sensors if r.get("temp_c") is not None]
    clocks = [r["clock_khz"] / 1000.0 for r in sensors if r.get("clock_khz") is not None]
    m["temp_max_c"] = max(temps) if temps else None
    m["temp_mean_c"] = sum(temps) / len(temps) if temps else None
    m["clock_min_mhz"] = min(clocks) if clocks else None
    m["clock_mean_mhz"] = sum(clocks) / len(clocks) if clocks else None
    flags = [r["throttled"] for r in sensors if r.get("throttled") is not None]
    union = 0
    for f in flags:
        union |= f
    m["throttled_union"] = hex(union) if flags else None

    restarts: dict = {"edgewatch": sum(_backwards(_nums(samples, k)) for k in ("frames", "dropped", "capped", "late"))}
    units: dict = {}
    for name in sorted({u for r in sensors for u in r.get("procs", {})}):
        rows = [(r["t"], r["procs"][name]) for r in sensors if r.get("procs", {}).get(name)]
        if not rows:
            continue
        cpu = None
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            cpu = (rows[-1][1]["cpu_s"] - rows[0][1]["cpu_s"]) / (rows[-1][0] - rows[0][0])
        pids = [p.get("pid") for _, p in rows if p.get("pid")]
        nr = [p["nrestarts"] for _, p in rows if isinstance(p.get("nrestarts"), int)]
        n = (sum(1 for a, b in zip(pids, pids[1:]) if a != b) + sum(1 for x, y in zip(nr, nr[1:]) if y > x)
             + _backwards([p["cpu_s"] for _, p in rows]))
        restarts[name] = n
        peaks = [p["peak_kb"] for _, p in rows if p.get("peak_kb") is not None]
        units[name] = {"peak_mb": max(peaks) / 1024.0 if peaks else None, "cpu_share": cpu,
                       "scope": rows[-1][1].get("scope"), "mem_basis": rows[-1][1].get("mem_basis")}
    m["units"], m["restarts"] = units, restarts

    def ok(value, test) -> bool:
        return value is not None and bool(test(value))

    criteria = {
        "fps": ok(m["fps"], lambda v: abs(v - target_fps) <= FPS_TOLERANCE * target_fps),
        "frame_age_p95": ok(m["frame_age_p95"], lambda v: v < FRAME_AGE_P95_MAX),
        "person_age": ok(m["person_age_max"], lambda v: v <= PERSON_AGE_MAX),
        "frames_lost": ok(m["frames_lost"], lambda v: v <= FRAMES_LOST_MAX),
        "no_restarts": sum(restarts.values()) == 0,
    }
    return {"metrics": m, "criteria": criteria, "criteria_passed": all(criteria.values())}


# ---------------------------------------------------------------- the report

def _f(v, spec=".2f"):
    return "not measured" if v is None else format(v, spec)


def _headline(report: dict) -> str:
    rc, g, c = report["rc"], report.get("guard"), report["conditions"]
    scored = report.get("scored_s", 0.0)
    if rc == RC_PASS:
        return f"Result: PASS (return code 0), {scored:.0f} s scored"
    if rc == RC_FAIL:
        return f"Result: FAIL (return code 1): a criterion was not met, {scored:.0f} s scored"
    what = {RC_GUARD: "stopped by the guard", RC_ERROR: "ended by an error"}.get(rc, "not passed")
    detail = ""
    if g:
        detail = (f": {g['reason']}, {_f(g.get('temp_c'), '.1f')} C at {g['at_s']:.0f} s into the run")
    elif report.get("error"):
        detail = f": {report['error']}"
    return (f"Result: NOT PASSED (return code {rc}), {what}{detail}; "
            f"{scored:.0f} s of {c['seconds']:.0f} s scored")


def _readme(report: dict) -> str:
    c, m, b = report["conditions"], report.get("metrics") or {}, report.get("before_start") or {}
    warn = report.get("warnings") or []
    lines = ["# IRO acceptance run", ""]
    if warn:
        lines += ["WARNING", ""] + [f"- {w}" for w in warn] + [""]
    lines += [_headline(report), "", "Conditions", ""]
    lines += [
        f"- Started: {c['started_utc']}",
        f"- Warm-up (not scored): {c['warmup_s']:.0f} s, then {c['seconds']:.0f} s scored (planned)",
        f"- Units asked for: {', '.join(c['units'])}; "
        + ("started by this run" if c["start_units"] else "not started (--no-start)"),
        f"- Guard: stop at {c['max_temp_c']} C, checked every second",
        f"- Poll rate: asked {c['poll_hz']} Hz, got {_f((report.get('polling') or {}).get('achieved_hz'), '.2f')} Hz, "
        f"{(report.get('polling') or {}).get('missed', 0)} missed polls",
        f"- Edgewatch: {c['perception_url']}",
        f"- Target fps: {_f(m.get('target_fps'), '.0f')}",
    ]
    if c.get("note"):
        lines.append(f"- Note: {c['note']}")
    lines += ["", "Before the start", ""]
    lines += [
        f"- Temperature {_f(b.get('temp_c'), '.1f')} C, ARM clock {_f(None if b.get('clock_khz') is None else b['clock_khz'] / 1000, '.0f')} MHz",
        f"- Throttle flags: {b.get('throttled_hex') or 'not measured'}"
        + (f" ({', '.join(b['throttled_decoded'])})" if b.get("throttled_decoded") else ""),
        f"- EXT5V_V: {b.get('ext5v') or 'not available'}",
        f"- Units before: " + ", ".join(f"{u} {s}" for u, s in (report.get("units_before") or {}).items()),
    ]
    e = report.get("edgewatch") or {}
    if e:
        lines += [f"- Source: {e.get('source')}; detector {e.get('detector')}; classifier {e.get('classifier')}; "
                  f"VLM {e.get('vlm')}",
                  f"- Profile: {e.get('profile')}"]
    lines += ["", "What happened", ""]
    lines += [f"- Ended by: {report['stopped'] or 'the end of the run'}"
              + (f" ({report['error']})" if report.get("error") else "")]
    lines += [f"- Units started by this run: {', '.join(report.get('started') or []) or 'none'}",
              f"- Units stopped by this run: "
              + (", ".join(f"{u} ({'confirmed' if s['confirmed'] else 'NOT CONFIRMED'})"
                           for u, s in (report.get("stops") or {}).items()) or "none"),
              f"- Backstop timer: {(report.get('backstop') or {}).get('note', 'not used')}",
              f"- Decider (Laya) ready: {report.get('laya_ready')}"]
    lines += ["", "Criteria (per criterion; the result above also needs a normal end)", ""]
    names = {"fps": ("delivered fps", f"{_f(m.get('fps'))} (target +-10%)", m.get("fps")),
             "frame_age_p95": ("frame age p95", f"{_f(m.get('frame_age_p95'), '.3f')} s (under {FRAME_AGE_P95_MAX})",
                               m.get("frame_age_p95")),
             "person_age": ("person age max", f"{_f(m.get('person_age_max'))} s (at most {PERSON_AGE_MAX})",
                            m.get("person_age_max")),
             "frames_lost": ("frames lost", f"{_f(m.get('frames_lost'), '.0f')} by `{m.get('frames_lost_counter')}` (none)",
                             m.get("frames_lost")),
             "no_restarts": ("no restarts", f"{sum((m.get('restarts') or {}).values())} seen", 0)}
    for k, (label, text, value) in names.items():
        state = "not measured" if value is None else ("pass" if report["criteria"].get(k) else "FAIL")
        lines.append(f"- {state}: {label} {text}")
    lines += ["", "Other numbers", "",
              f"- Frame age p50 {_f(m.get('frame_age_p50'), '.3f')} s, max {_f(m.get('frame_age_max'), '.3f')} s",
              f"- Person age p95 {_f(m.get('person_age_p95'))} s, polls that saw an error {m.get('person_error_polls')}, "
              f"calls {_f(m.get('person_calls'), '.0f')}",
              f"- Capped frames {_f(m.get('capped'), '.0f')}; dropped {_f(m.get('dropped'), '.0f')}; late {_f(m.get('late'), '.0f')}",
              f"- Temperature max {_f(m.get('temp_max_c'), '.1f')} C, mean {_f(m.get('temp_mean_c'), '.1f')} C "
              f"(whole run max {_f(report.get('temp_max_whole_run_c'), '.1f')} C)",
              f"- ARM clock min {_f(m.get('clock_min_mhz'), '.0f')} MHz, mean {_f(m.get('clock_mean_mhz'), '.0f')} MHz",
              f"- Throttle flags new during the run: {report.get('throttled_new_hex') or 'not measured'}"
              + (f" ({', '.join(report['throttled_new_decoded'])})" if report.get("throttled_new_decoded") else "")]
    for name, u in (m.get("units") or {}).items():
        share = "not measured" if u["cpu_share"] is None else f"{u['cpu_share'] * 100:.0f}% of a core"
        lines.append(f"- {name}: peak memory {_f(u['peak_mb'], '.0f')} MB, CPU {share} "
                     f"({u.get('scope')}; memory from {u.get('mem_basis')})")
    if report.get("evaluate_error"):
        lines += ["", f"The scoring failed: {report['evaluate_error']}"]
    return "\n".join(lines) + "\n"


def _write_report(out: Path, report: dict, samples: list[dict], sensors: list[dict]) -> None:
    """Each file is written on its own, so a failure in one still leaves the others."""
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for name, text in (("report.json", lambda: json.dumps(report, indent=2, default=str)),
                       ("samples.jsonl", lambda: "".join(json.dumps(s, default=str) + "\n" for s in samples)),
                       ("sensors.jsonl", lambda: "".join(json.dumps(s, default=str) + "\n" for s in sensors))):
        try:
            (out / name).write_text(text(), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            problems.append(f"{name}: {e}")
    try:
        readme = _readme(report)
    except Exception as e:  # noqa: BLE001 - a formatting bug must not lose the run
        readme = (f"# IRO acceptance run\n\nThe full README could not be built ({type(e).__name__}: {e}).\n\n"
                  f"rc {report.get('rc')}, stopped {report.get('stopped')}, error {report.get('error')}\n"
                  f"stops: {report.get('stops')}\nsee report.json and samples.jsonl\n")
    (out / "README.md").write_text(readme, encoding="utf-8")
    if problems:
        raise OSError("; ".join(problems))


def validate(args) -> list[str]:
    bad = []
    if not args.seconds > 0:
        bad.append("--seconds must be above 0")
    if not args.warmup >= 0:
        bad.append("--warmup must be 0 or more")
    if not args.poll_hz > 0:
        bad.append("--poll-hz must be above 0")
    if not 30 <= args.max_temp <= 90:
        bad.append("--max-temp must be between 30 and 90 C")
    if not args.units or not all(re.fullmatch(r"[A-Za-z0-9_.@:-]+", u) for u in args.units):
        bad.append("--units needs at least one plain unit name")
    return bad


# ---------------------------------------------------------------- the run

def _word(out: str) -> str:
    lines = out.strip().splitlines()
    return lines[0].strip() if lines else "unknown"


def _running(word: str) -> bool:
    return word in ("active", "activating", "reloading", "deactivating")


class _Run:
    def __init__(self, cfg: dict, args, io):
        self.cfg, self.args, self.io = cfg, args, io
        self.units = list(args.units)
        self.watch = list(dict.fromkeys(self.units + WATCHED))
        self.started: list[str] = []
        self.before: dict[str, str] = {}
        self.samples: list[dict] = []
        self.sensors: list[dict] = []
        self.stopped: str | None = None
        self.error: str | None = None
        self.rc: int | None = None  # set by whatever ends the run; a normal end is scored at the end
        self.guard: dict | None = None
        self.warnings: list[str] = []
        self.stops: dict[str, dict] = {}
        self.backstop: dict = {"armed": False, "note": "not armed"}
        self.target_fps = 15.0
        self.first_state: dict | None = None
        self.pre: dict = {}
        self.t_begin = io.now()
        self.t0: float | None = None
        self.unreadable = 0
        self.idents: dict[str, dict] = {}
        self.laya_ready_s: float | None = None
        self.laya_note: str | None = None
        self.polls = self.missed = 0
        self.last_sensor: float | None = None

    # -- helpers
    def _safe(self, fn, default=None):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - a flaky reading is a missing reading
            return default

    def take(self) -> dict:
        """One sensor reading (temperature first; no /proc work)."""
        r = self._safe(lambda: dict(self.io.read_sensors()), {})
        r["mono"] = self.io.now()
        return r

    def guard_check(self, r: dict) -> bool:
        temp = r.get("temp_c")
        self.unreadable = self.unreadable + 1 if temp is None else 0
        reason = None
        if temp is not None and temp >= self.args.max_temp:
            reason, self.stopped = f"temperature reached {self.args.max_temp:g} C", "temperature"
        elif self.unreadable >= MAX_UNREADABLE:
            reason, self.stopped = f"temperature unreadable {MAX_UNREADABLE} times in a row", "temperature-unreadable"
        if reason is None:
            return False
        self.rc = RC_GUARD
        self.guard = {"reason": reason, "temp_c": temp, "at_s": r["mono"] - self.t_begin}
        return True

    def sensor_tick(self) -> bool:
        """Read the sensors if due; True when the guard fired."""
        now = self.io.now()
        if self.last_sensor is not None and now - self.last_sensor < SENSOR_EVERY_S - 1e-9:
            return False
        self.last_sensor = now
        r = self.take()
        self.sensors.append(r)
        if self.guard_check(r):
            return True
        r["procs"] = self.unit_procs(now)
        return False

    def identity(self, unit: str, now: float) -> dict:
        got = self.idents.get(unit)
        if got and now - got["at"] < IDENTITY_EVERY_S - 1e-9:
            return got
        code, text = self.io.systemctl("show", "-p", "MainPID", "-p", "NRestarts", "-p", "ControlGroup", unit)
        kv = parse_show(text) if code == 0 else {}
        try:
            pid = int(kv.get("MainPID", "0") or 0)
        except ValueError:
            pid = 0
        try:
            nr = int(kv["NRestarts"]) if "NRestarts" in kv else None
        except ValueError:
            nr = None
        got = {"at": now, "pid": pid, "nrestarts": nr, "cgroup": kv.get("ControlGroup") or None}
        self.idents[unit] = got
        return got

    def unit_procs(self, now: float) -> dict:
        procs = {}
        for u in self.units:
            ident = self._safe(lambda u=u: self.identity(u, now))
            if not ident:
                continue
            p = None
            if ident["cgroup"]:
                st = self._safe(lambda: self.io.cgroup(ident["cgroup"]))
                if st:
                    p = {"cpu_s": st["cpu_s"], "rss_kb": st["rss_kb"], "scope": "whole unit (cgroup)",
                         "peak_kb": st["peak_kb"] if st["peak_kb"] is not None else st["rss_kb"],
                         "mem_basis": "memory.peak" if st["peak_kb"] is not None else "summed RSS, sampled"}
            if p is None and ident["pid"]:
                st = self._safe(lambda: self.io.proc(ident["pid"]))
                if st:
                    p = {"cpu_s": st["cpu_s"], "rss_kb": st["rss_kb"], "scope": "main process only",
                         "peak_kb": st["hwm_kb"], "mem_basis": "VmHWM"}
                else:
                    self.idents.pop(u, None)  # gone or restarted: look it up again next time
            if p is not None:
                p["pid"], p["nrestarts"] = ident["pid"], ident["nrestarts"]
                procs[u] = p
        return procs

    # -- phases
    def preflight(self) -> bool:
        """False when nothing may start."""
        for u in self.watch:
            self.before[u] = _word(self._safe(lambda u=u: self.io.systemctl("is-active", u), (1, "unknown"))[1])
        self.pre = self.take()
        temp = self.pre.get("temp_c")
        if temp is None:
            self.stopped, self.error = "refused", "the temperature cannot be read: the guard would be blind, nothing started"
        elif temp >= self.args.max_temp:
            self.stopped, self.error = "refused", (f"already at {temp:.1f} C (limit {self.args.max_temp:g} C): "
                                                   "let it cool, nothing started")
        else:
            return True
        self.rc = RC_ERROR
        return False

    def arm_backstop(self) -> None:
        will = [u for u in self.watch if not _running(self.before.get(u, "unknown"))]
        name = f"iro-acceptance-backstop-{os.getpid()}"
        secs = int(STATE_WAIT_S + self.args.warmup + self.args.seconds + BACKSTOP_SLACK_S)
        code, text = self._safe(lambda: self.io.systemd_run(
            f"--unit={name}", f"--on-active={secs}s", "--collect", "systemctl", "--user", "stop", *will), (1, "raised"))
        self.backstop = {"armed": code == 0, "unit": name, "after_s": secs, "units": will,
                         "note": f"armed ({name}.timer, {secs} s)" if code == 0 else f"NOT armed: {text}"}
        if code != 0:
            self.warnings.append(f"the backstop timer could not be armed ({text}): "
                                 "if this process is killed outright, nothing stops the units")

    def start(self) -> None:
        if not self.args.no_start:
            self.arm_backstop()
            for u in self.units:
                if _running(self.before.get(u, "unknown")):
                    continue  # already running: not ours to start, and not ours to stop
                self.started.append(u)  # before the call: a half-started unit is stopped too
                code, text = self.io.systemctl("start", u)
                if code != 0:
                    raise RuntimeError(f"could not start {u}: {text}")

    def wait_state(self) -> dict | None:
        deadline = self.io.now() + STATE_WAIT_S
        while True:
            st = self.io.get_state()
            if st is not None:
                return st
            if self.io.now() >= deadline:
                raise RuntimeError(f"/state did not answer within {STATE_WAIT_S:.0f} s")
            if self.sensor_tick():
                return None
            self.io.sleep(1.0)

    def measure(self, first: dict) -> None:
        io, a = self.io, self.args
        self.first_state = first
        self.t0 = t0 = io.now()
        total, tick = a.warmup + a.seconds, 1.0 / a.poll_hz
        next_tick, misses = t0, 0
        while True:
            now = io.now()
            t = now - t0
            if t >= total:
                break
            st = io.get_state()
            self.polls += 1
            if st is None:
                self.missed += 1
                misses += 1
            else:
                misses = 0
                self.samples.append({**st, "t": t, "warmup": t < a.warmup})
                cam = (st.get("settings") or {}).get("camera_fps")
                if isinstance(cam, (int, float)) and cam > 0:
                    self.target_fps = float(cam)
            if self.sensor_tick():
                break
            if self.laya_ready_s is None and self.laya_note is None and "iro-body" in self.units:
                dec = ((self._safe(self.io.control_state) or {}).get("decider")) or {}
                if dec.get("running"):
                    self.laya_ready_s = round(io.now() - t0, 1)
                elif dec.get("enabled") is False:
                    self.laya_note = "decider disabled"
            if misses >= MAX_MISSES:
                self.stopped, self.rc = "state-lost", RC_ERROR
                self.error = f"/state stopped answering ({MAX_MISSES} polls in a row)"
                break
            next_tick += tick  # sleep to a deadline, not a fixed time after the work
            now = io.now()
            if next_tick < now:
                next_tick = now  # behind: do not burst to catch up
            io.sleep(next_tick - now)

    # -- the end: runs on every exit, signals ignored
    def finish(self) -> None:
        io = self.io
        r = self.take()  # the guard once more, on every exit
        self.sensors.append(r)
        if r.get("temp_c") is not None and r["temp_c"] >= self.args.max_temp and self.guard is None:
            self.guard = {"reason": f"temperature reached {self.args.max_temp:g} C at the end of the run",
                          "temp_c": r["temp_c"], "at_s": r["mono"] - self.t_begin}
            if self.stopped is None:
                self.stopped, self.rc = "temperature", RC_GUARD
        cand = list(self.started)  # only units that were not running before the start
        guard_fired = self.stopped in ("temperature", "temperature-unreadable") or self.guard is not None
        for u in self.watch:
            word = _word(self._safe(lambda u=u: io.systemctl("is-active", u), (1, "unknown"))[1])
            new = _running(word) and not _running(self.before.get(u, "unknown"))
            if u not in cand and ((new and not self.args.no_start) or (guard_fired and _running(word))):
                cand.append(u)
        order = [x for x in ("iro-agent", "iro-body", "iro-perception") if x in cand]
        order += [u for u in cand if u not in order]
        for u in order:
            code, text = self._safe(lambda u=u: io.systemctl("stop", u), (1, "raised"))
            if code != 0:
                code, text = self._safe(lambda u=u: io.systemctl("stop", u), (1, "raised"))  # once more
            word = _word(self._safe(lambda u=u: io.systemctl("is-active", u), (1, "unknown"))[1])
            confirmed = word in ("inactive", "failed")
            self.stops[u] = {"rc": code, "state_after": word, "confirmed": confirmed, "message": text}
            if not confirmed:
                msg = f"{u} could not be confirmed stopped (is-active says {word!r}): stop it by hand"
                self.warnings.append(msg)
                print("WARNING: " + msg, file=sys.stderr)
                self.rc = RC_ERROR
        if self.backstop.get("armed"):
            code, text = self._safe(lambda: io.systemctl("stop", self.backstop["unit"] + ".timer"), (1, "raised"))
            self.backstop["cancelled"] = code == 0
            self.backstop["note"] += "; cancelled" if code == 0 else f"; NOT cancelled ({text})"
            if code != 0:
                self.warnings.append("the backstop timer could not be cancelled; it will run `systemctl --user stop` "
                                     "later (harmless if the units are already stopped)")

    # -- the report
    def report(self, conditions: dict) -> dict:
        a = self.args
        t0 = self.t0 if self.t0 is not None else self.t_begin
        for r in self.sensors:
            r["t"] = round(r.pop("mono") - t0, 3)
        scored = [s for s in self.samples if not s["warmup"]]
        scored_sensors = [r for r in self.sensors if r["t"] >= a.warmup]
        result: dict
        try:
            result = evaluate(scored, scored_sensors, self.target_fps)
        except Exception as e:  # noqa: BLE001
            result = {"metrics": {}, "criteria": {}, "criteria_passed": False,
                      "evaluate_error": f"{type(e).__name__}: {e}"}
        if self.rc is None:  # a normal end
            self.rc = RC_PASS if result["criteria_passed"] else RC_FAIL
        temps = [r["temp_c"] for r in self.sensors if r.get("temp_c") is not None]
        flags0 = self.pre.get("throttled")
        seen = 0
        for r in self.sensors:
            seen |= r.get("throttled") or 0
        new = seen & ~(flags0 or 0)
        span = (scored[-1]["t"] - a.warmup) if scored else 0.0
        pol = [s["t"] for s in self.samples]
        e = self.first_state or {}
        report = {
            "conditions": conditions, "stopped": self.stopped, "error": self.error, "rc": self.rc,
            "passed": self.rc == RC_PASS, "scored_s": max(0.0, round(span, 1)), "guard": self.guard,
            "warnings": self.warnings, "started": self.started, "stops": self.stops, "backstop": self.backstop,
            "units_before": self.before,
            "before_start": {"temp_c": self.pre.get("temp_c"), "clock_khz": self.pre.get("clock_khz"),
                             "throttled_hex": None if flags0 is None else hex(flags0),
                             "throttled_decoded": decode_throttle(flags0), "ext5v": self.pre.get("ext5v")},
            "edgewatch": {"source": e.get("source"), "detector": e.get("detector"), "classifier": e.get("classifier"),
                          "vlm": e.get("vlm"), "settings": e.get("settings"),
                          "profile": e.get("profile", "not in /state (see IRO_EMOTION_CONFIG in ~/.config/iro/iro.env)")}
            if e else {},
            "laya_ready": (f"{self.laya_ready_s} s after the eyes answered" if self.laya_ready_s is not None
                           else (self.laya_note or "not ready")),
            "laya_ready_s": self.laya_ready_s,
            "polling": {"asked_hz": a.poll_hz, "polls": self.polls, "missed": self.missed,
                        "achieved_hz": (len(pol) - 1) / (pol[-1] - pol[0]) if len(pol) >= 2 and pol[-1] > pol[0] else None},
            "temp_max_whole_run_c": max(temps) if temps else None,
            "throttled_new_hex": hex(new) if self.sensors else None, "throttled_new_decoded": decode_throttle(new),
            **result,
        }
        return report


def run(cfg: dict, args, io) -> int:
    problems = validate(args)
    if problems:
        print("acceptance: " + "; ".join(problems), file=sys.stderr)
        return RC_ERROR
    out = Path(args.out) if args.out else Path("runs") / (
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-acceptance")
    conditions = {
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": args.seconds, "warmup_s": args.warmup, "max_temp_c": args.max_temp,
        "poll_hz": args.poll_hz, "units": list(args.units), "start_units": not args.no_start,
        "perception_url": (cfg.get("perception") or {}).get("url"), "note": getattr(args, "note", None),
    }
    r = _Run(cfg, args, io)

    def on_signal(signum, frame):
        raise Terminated(signal.Signals(signum).name)

    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    old = {}
    for s in sigs[1:]:  # SIGINT already raises KeyboardInterrupt
        try:
            old[s] = signal.signal(s, on_signal)
        except (ValueError, OSError):  # not the main thread
            pass
    try:
        try:
            if r.preflight():
                r.pre["ext5v"] = r._safe(io.ext5v) if hasattr(io, "ext5v") else None
                r.start()
                first = r.wait_state()
                if first is not None and r.stopped is None:
                    r.measure(first)
        except Terminated as e:
            r.stopped, r.error, r.rc = "signal", f"killed by {e}", RC_ERROR
        except KeyboardInterrupt:
            r.stopped, r.error, r.rc = "interrupted", "interrupted (Ctrl+C)", RC_ERROR
        except Exception as e:  # noqa: BLE001 - every failure must still stop the units and write the report
            r.stopped, r.error, r.rc = "error", f"{type(e).__name__}: {e}", RC_ERROR
    finally:
        held = {}
        for s in sigs:  # nothing may cut the stops short
            try:
                held[s] = signal.signal(s, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        try:
            try:
                r.finish()
            except BaseException as e:  # noqa: BLE001 - report it, keep going
                r.error = (r.error + "; " if r.error else "") + f"cleanup failed: {type(e).__name__}: {e}"
                r.rc = RC_ERROR
                r.warnings.append(f"cleanup failed ({e}): check `systemctl --user list-units 'iro-*'`")
        finally:
            for s, h in held.items():
                try:
                    signal.signal(s, old.get(s, h))
                except (ValueError, OSError):
                    pass

    report = r.report(conditions)
    try:
        _write_report(out, report, r.samples, r.sensors)
    except OSError as e:
        print(f"could not write the whole report to {out}: {e}", file=sys.stderr)
    print(f"acceptance: {_headline(report)}; report in {out}")
    return report["rc"]
