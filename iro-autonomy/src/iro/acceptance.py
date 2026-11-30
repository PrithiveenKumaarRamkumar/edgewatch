"""python -m iro acceptance: a short, timed run on the robot, with a temperature guard.

It starts the systemd user units (unless --no-start), polls edgewatch's /state, reads the sensors, and stops
the units it started when the run ends, however it ends. At --max-temp it stops them early.
The Pi 5 has no cooler yet, so the runs are short (spec D16, D17).

How it avoids leaving units running:
- a try/finally stops what the run started, on a normal end, the guard, an error, Ctrl+C, SIGTERM, SIGHUP
  and /state going away; the stops are checked with `is-active`, retried once, and a failure is reported;
- a dropped `ssh` session sends no signal unless it had a terminal (`ssh -t`): sshd hangs up only sessions
  that have one. The run then goes on to its planned end, with the guard on, and stops the units as usual;
- SIGINT, SIGTERM and SIGHUP are ignored while the stops run, and `systemctl stop` runs in its own session,
  so a second Ctrl+C cannot cut a stop short;
- a systemd timer (the backstop) stops the units anyway if this process is killed outright (SIGKILL, out of
  memory): it is armed before the start and cancelled at the end;
- one run at a time: it refuses to start while another `iro acceptance` process is alive. A backstop left
  armed by a run that has ended would fire during this one, so its job is done first: the units it lists are
  stopped, then it is cancelled.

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
BACKSTOP_PREFIX = "iro-acceptance-backstop-"
MEM_PEAK = "memory.peak (cgroup, includes page cache)"
MEM_RSS = "summed VmRSS (sampled peak)"
MEM_HWM = "VmHWM (main process only)"
LATE_MEANS = ("a late frame arrived more than 1.5 frame periods after the previous one, whether the camera or the "
              "processing was slow: read it beside fps and capped")
FRAME_AGE_MEANS = ("frame age is now_wall - frame_wall: from when edgewatch read the frame from the camera to the "
                   "/state answer, so it includes the processing. Time the frame waited in the camera's V4L2 buffer "
                   "before that read is not counted, so the real age is larger")
_UNIT_NAME = re.compile(r"[A-Za-z0-9_.@:-]+")
_IRO_VALUE_OPTIONS = ("--config", "--set", "--backend")  # python -m iro's options that take a value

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


def parse_ext5v(text: str) -> float | None:
    """`EXT5V_V volt(24)=5.10000000V` -> 5.1"""
    m = re.search(r"=\s*([0-9]+(?:\.[0-9]+)?)\s*V", text)
    return float(m.group(1)) if m else None


def decode_throttle(value: int | None) -> list[str]:
    if value is None:
        return []
    return [name for bit, name in THROTTLE_BITS.items() if value & (1 << bit)]


def is_acceptance(argv: list[str]) -> bool:
    """True for the argv of `python [options] -m iro [--config X --set Y ...] acceptance ...`. A shell running
    such a line (`bash -c "... -m iro acceptance ..."`) holds it as one argument, so it does not count."""
    rest = None
    for i, word in enumerate(argv):
        if word == "-m" and i + 1 < len(argv) and argv[i + 1] in ("iro", "iro.__main__"):
            rest = argv[i + 2:]
            break
        if word in ("-miro", "-miro.__main__"):
            rest = argv[i + 1:]
            break
    if rest is None:
        return False
    skip = False
    for word in rest:  # the first word that is not an option, or an option's value, is the command
        if skip:
            skip = False
        elif word.startswith("-"):
            skip = len(word) > 2 and "=" not in word and any(o.startswith(word) for o in _IRO_VALUE_OPTIONS)
        else:
            return word == "acceptance"
    return False


def stop_targets(text: str | None) -> list[str] | None:
    """The units after `stop` in a backstop's command (`systemctl show`'s ExecStart, or its description);
    None when the text has no `stop`."""
    words = (text or "").replace(";", " ; ").split()
    if "stop" not in words:
        return None
    out = []
    for word in words[words.index("stop") + 1:]:
        if not _UNIT_NAME.fullmatch(word):
            break
        out.append(word)
    return out


def _stop_order(units: list[str]) -> list[str]:
    """The agent first, then the body, then the eyes, then anything else."""
    first = [u for u in ("iro-agent", "iro-body", "iro-perception") if u in units]
    return first + [u for u in units if u not in first]


# ---------------------------------------------------------------- the robot's side

class RealIO:
    """/state over HTTP, /sys, vcgencmd, /proc, cgroups, `systemctl --user` and `systemd-run --user`."""

    def __init__(self, perception_url: str, control_url: str | None = None, root: str = "/",
                 clk_tck: int | None = None):
        self.root = Path(root)  # where /sys and /proc are (tests point it at a fake tree)
        self.clk_tck = clk_tck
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

        temp = num(str(self.root / "sys/class/thermal/thermal_zone0/temp"))  # first: the guard needs it before anything slow
        clock = num(str(self.root / "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"))
        out = self._vcgencmd("get_throttled")
        return {"temp_c": None if temp is None else temp / 1000.0, "clock_khz": clock,
                "throttled": parse_throttled(out) if out else None}

    def ext5v(self) -> float | None:
        out = self._vcgencmd("pmic_read_adc", "EXT5V_V")
        return parse_ext5v(out) if out else None

    def _run(self, argv: list[str], timeout: float) -> tuple[int, str]:
        try:
            p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout,
                               start_new_session=_POSIX)  # a Ctrl+C in our terminal does not reach it
            return p.returncode, (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as e:
            return 1, str(e)

    def systemctl(self, *args: str) -> tuple[int, str]:
        timeout = 5 if args and args[0] in ("show", "is-active", "list-units") else 60
        return self._run(["systemctl", "--user", *args], timeout)

    def systemd_run(self, *args: str) -> tuple[int, str]:
        if not shutil.which("systemd-run"):
            return 127, "systemd-run not found"
        return self._run(["systemd-run", "--user", *args], 10)

    def proc(self, pid: int) -> dict | None:
        try:
            status = parse_status((self.root / f"proc/{pid}/status").read_text(errors="replace"))
            ticks = parse_proc_stat((self.root / f"proc/{pid}/stat").read_text(errors="replace"))
            if ticks is None or "VmHWM" not in status or "VmRSS" not in status:
                return None
            return {"hwm_kb": status["VmHWM"], "rss_kb": status["VmRSS"], "cpu_s": ticks / (self.clk_tck or os.sysconf("SC_CLK_TCK"))}
        except (OSError, ValueError):
            return None

    def acceptance_runs(self) -> dict[int, str] | None:
        """Other live `iro acceptance` processes, {pid: command line}, read from /proc. None when /proc can't be
        listed. A process that ends meanwhile is skipped, and so is a zombie (its command line is empty)."""
        me = os.getpid()
        try:
            pids = [int(d.name) for d in (self.root / "proc").iterdir() if d.name.isdigit()]
        except OSError:
            return None
        out = {}
        for pid in pids:
            if pid == me:
                continue
            try:
                raw = (self.root / f"proc/{pid}/cmdline").read_bytes()
            except OSError:
                continue
            argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
            if is_acceptance(argv):
                out[pid] = " ".join(argv)
        return out

    def cgroup(self, path: str) -> dict | None:
        """CPU and memory of a whole unit (its main process and the children, e.g. Laya's worker)."""
        base = self.root / "sys/fs/cgroup" / path.lstrip("/")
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
                    rss += parse_status((self.root / f"proc/{pid}/status").read_text(errors="replace")).get("VmRSS", 0)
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
        n = 0  # one real restart counts once, whichever of pid, NRestarts and CPU shows it
        for (_, x), (_, y) in zip(rows, rows[1:]):
            if ((x.get("pid") and y.get("pid") and x["pid"] != y["pid"])
                    or (isinstance(x.get("nrestarts"), int) and isinstance(y.get("nrestarts"), int)
                        and y["nrestarts"] > x["nrestarts"])
                    or y["cpu_s"] < x["cpu_s"]):
                n += 1
        restarts[name] = n
        mem: dict = {}
        for _, p in rows:
            for label, kb in (p.get("mem_kb") or {}).items():
                if kb is not None:
                    mem[label] = max(mem.get(label, 0), kb)
        units[name] = {"memory_mb": {k: v / 1024.0 for k, v in mem.items()}, "cpu_share": cpu,
                       "scope": rows[-1][1].get("scope")}
    m["units"], m["restarts"], m["restarts_measured"] = units, restarts, bool(units)

    def ok(value, test) -> bool:
        return value is not None and bool(test(value))

    criteria = {
        "fps": ok(m["fps"], lambda v: abs(v - target_fps) <= FPS_TOLERANCE * target_fps),
        "frame_age_p95": ok(m["frame_age_p95"], lambda v: v < FRAME_AGE_P95_MAX),
        "person_age": ok(m["person_age_max"], lambda v: v <= PERSON_AGE_MAX),
        "frames_lost": ok(m["frames_lost"], lambda v: v <= FRAMES_LOST_MAX),
        "no_restarts": bool(units) and sum(restarts.values()) == 0,  # no unit numbers read = not measured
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
    if report.get("stopped") == "refused":
        done = ("nothing was started, and an earlier run's leftover backstop was dealt with first (see below)"
                if report.get("leftover_backstops") else "nothing was started or stopped")
        return f"Result: NOT PASSED (return code {rc}), refused to start: {report.get('error')}; {done}"
    what = {RC_GUARD: "stopped by the guard", RC_ERROR: "ended by an error"}.get(rc, "not passed")
    detail = ""
    if g:
        detail = (f": {g['reason']}, {_f(g.get('temp_c'), '.1f')} C at t = {g['at_s']:.0f} s")
    elif report.get("error"):
        detail = f": {report['error']}"
    return (f"Result: NOT PASSED (return code {rc}), {what}{detail}; "
            f"{scored:.0f} s of {c['seconds']:.0f} s scored")


def _camera_text(mode) -> str:
    if not isinstance(mode, dict):
        return "not in /state"
    text = (f"{mode.get('backend')} {mode.get('fourcc')} {mode.get('width')}x{mode.get('height')}, "
            f"driver {mode.get('driver_fps')} fps")
    return text + (f", WARNING: {mode['mismatch']}" if mode.get("mismatch") else "")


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
        f"- Times (t) count from {report.get('clock_zero', 'the start of the run')}; the scored part starts at "
        f"t = {c['warmup_s']:.0f} s",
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
        f"- EXT5V_V: {'not available' if b.get('ext5v') is None else format(b['ext5v'], '.2f') + ' V'}",
        f"- Units before: " + ", ".join(f"{u} {s}" for u, s in (report.get("units_before") or {}).items()),
    ]
    if report.get("units_before_leftovers"):
        lines.append("- Units before an earlier run's leftovers were stopped: "
                     + ", ".join(f"{u} {s}" for u, s in report["units_before_leftovers"].items()))
    e = report.get("edgewatch") or {}
    if e:
        lines += [f"- Source: {e.get('source')}; detector {e.get('detector')}; classifier {e.get('classifier')}; "
                  f"VLM {e.get('vlm')}",
                  f"- Camera, as read back: {_camera_text(e.get('camera_mode'))}; picture {e.get('frame_size')}",
                  f"- Profile: {e.get('profile')}"]
    lines += ["", "What happened", ""]
    lines += [f"- Ended by: {report['stopped'] or 'the end of the run'}"
              + (f" ({report['error']})" if report.get("error") else "")]
    lines += [f"- Units started by this run: {', '.join(report.get('started') or []) or 'none'}",
              f"- Units stopped by this run: "
              + (", ".join(f"{u} ({'confirmed' if s['confirmed'] else 'NOT CONFIRMED'})"
                           for u, s in (report.get("stops") or {}).items()) or "none"),
              f"- Backstop timer: {(report.get('backstop') or {}).get('note', 'not used')}"]
    left = report.get("leftover_backstops") or []
    lines.append("- Backstop timers left by earlier runs, dealt with before the start: " + ("" if left else "none"))
    for x in left:
        done = ", ".join(f"{u} ({'confirmed' if s['confirmed'] else 'NOT CONFIRMED'})"
                         for u, s in (x.get("stops") or {}).items())
        lines.append(f"  - {x['timer']} ({x.get('state')}): {x.get('note')}" + (f"; stopped {done}" if done else ""))
    lines += [f"- Decider (Laya) ready: {report.get('laya_ready')}"]
    lines += ["", "Criteria (per criterion; the result above also needs a normal end)", ""]
    names = {"fps": ("delivered fps", f"{_f(m.get('fps'))} (target +-10%)", m.get("fps")),
             "frame_age_p95": ("frame age p95", f"{_f(m.get('frame_age_p95'), '.3f')} s (under {FRAME_AGE_P95_MAX})",
                               m.get("frame_age_p95")),
             "person_age": ("person age max", f"{_f(m.get('person_age_max'))} s (at most {PERSON_AGE_MAX})",
                            m.get("person_age_max")),
             "frames_lost": ("frames lost", f"{_f(m.get('frames_lost'), '.0f')} by `{m.get('frames_lost_counter')}` (none)",
                             m.get("frames_lost")),
             "no_restarts": ("no restarts", f"{sum((m.get('restarts') or {}).values())} seen",
                             sum((m.get('restarts') or {}).values()) if m.get("restarts_measured") else None)}
    for k, (label, text, value) in names.items():
        state = "not measured" if value is None else ("pass" if report["criteria"].get(k) else "FAIL")
        lines.append(f"- {state}: {label} {text}")
    lines += ["", "Other numbers", "",
              f"- Frame age p50 {_f(m.get('frame_age_p50'), '.3f')} s, max {_f(m.get('frame_age_max'), '.3f')} s",
              f"- Frame age means: {FRAME_AGE_MEANS}",
              f"- Person age p95 {_f(m.get('person_age_p95'))} s, polls that saw an error {m.get('person_error_polls')}, "
              f"calls {_f(m.get('person_calls'), '.0f')}",
              f"- Capped frames {_f(m.get('capped'), '.0f')}; dropped {_f(m.get('dropped'), '.0f')}; late {_f(m.get('late'), '.0f')}",
              f"- Late means: {LATE_MEANS}",
              f"- Temperature max {_f(m.get('temp_max_c'), '.1f')} C, mean {_f(m.get('temp_mean_c'), '.1f')} C "
              f"(whole run max {_f(report.get('temp_max_whole_run_c'), '.1f')} C)",
              f"- ARM clock min {_f(m.get('clock_min_mhz'), '.0f')} MHz, mean {_f(m.get('clock_mean_mhz'), '.0f')} MHz",
              f"- Throttle flags new during the run: {report.get('throttled_new_hex') or 'not measured'}"
              + (f" ({', '.join(report['throttled_new_decoded'])})" if report.get("throttled_new_decoded") else "")]
    for name, u in (m.get("units") or {}).items():
        share = "not measured" if u["cpu_share"] is None else f"{u['cpu_share'] * 100:.0f}% of a core"
        mem = "; ".join(f"{label} {v:.0f} MB" for label, v in (u.get("memory_mb") or {}).items()) or "not measured"
        lines.append(f"- {name} ({u.get('scope')}): CPU {share}; peak memory: {mem}")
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
    if not args.poll_hz >= 1:
        bad.append("--poll-hz must be at least 1 (the guard runs every second)")
    if not 30 <= args.max_temp <= 90:
        bad.append("--max-temp must be between 30 and 90 C")
    if not args.units or not all(_UNIT_NAME.fullmatch(u) for u in args.units):
        bad.append("--units needs at least one plain unit name")
    return bad


# ---------------------------------------------------------------- the run

def _say(msg: str, err: bool = True) -> None:
    try:
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)
    except Exception:  # noqa: BLE001 - EIO on a hung-up terminal, a broken pipe after a dropped ssh session
        pass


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
        self.scope: dict[str, str] = {}  # per unit: "cgroup" or "main", fixed by the first good reading
        self.cg_fail: dict[str, int] = {}
        self.leftovers: list[dict] = []  # backstops left by earlier runs, and what was done with each
        self.before_leftovers: dict[str, str] | None = None  # the units' state before those were dealt with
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
        self.guard = {"reason": reason, "temp_c": temp, "at_mono": r["mono"]}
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
        """Per unit, one source for the whole run (the cgroup, else the main process): a failed read skips the
        sample instead of switching source, which would look like a restart."""
        procs = {}
        for u in self.units:
            ident = self._safe(lambda u=u: self.identity(u, now))
            if not ident:
                continue
            scope = self.scope.get(u)
            use_cg = scope == "cgroup" or (scope is None and ident["cgroup"] and self.cg_fail.get(u, 0) < 3)
            if use_cg:
                st = self._safe(lambda: self.io.cgroup(ident["cgroup"])) if ident["cgroup"] else None
                if not st:
                    self.cg_fail[u] = self.cg_fail.get(u, 0) + 1
                    self.idents.pop(u, None)  # look the unit up again
                    continue
                self.scope[u] = "cgroup"
                p = {"cpu_s": st["cpu_s"], "scope": "whole unit (cgroup)",
                     "mem_kb": {MEM_PEAK: st["peak_kb"], MEM_RSS: st["rss_kb"]}}
            else:
                st = self._safe(lambda: self.io.proc(ident["pid"])) if ident["pid"] else None
                if not st:
                    self.idents.pop(u, None)  # gone or restarted: look it up again next time
                    continue
                self.scope[u] = "main"
                p = {"cpu_s": st["cpu_s"], "scope": "main process only", "mem_kb": {MEM_HWM: st["hwm_kb"]}}
            p["pid"], p["nrestarts"] = ident["pid"], ident["nrestarts"]
            procs[u] = p
        return procs

    # -- phases
    def read_before(self) -> None:
        for u in self.watch:
            self.before[u] = _word(self._safe(lambda u=u: self.io.systemctl("is-active", u), (1, "unknown"))[1])

    def preflight(self) -> bool:
        """False when nothing may start: another run is alive, or it is too hot or the temperature can't be
        read. Nothing is started, armed or stopped here."""
        self.read_before()
        self.pre = self.take()
        others = self._safe(lambda: self.io.acceptance_runs())  # {pid: command line}; None: it can't tell
        temp = self.pre.get("temp_c")
        if others is None:
            self.stopped, self.error = "refused", ("cannot tell whether another `iro acceptance` is running "
                                                   "(/proc unreadable): nothing started")
        elif others:
            pid, cmd = sorted(others.items())[0]
            self.stopped, self.error = "refused", (f"another `iro acceptance` is running (pid {pid}: {cmd}): "
                                                   "let it end, then run this again; nothing started")
        elif temp is None:
            self.stopped, self.error = "refused", "the temperature cannot be read: the guard would be blind, nothing started"
        elif temp >= self.args.max_temp:
            self.stopped, self.error = "refused", (f"already at {temp:.1f} C (limit {self.args.max_temp:g} C): "
                                                   "let it cool, nothing started")
        else:
            return True
        self.rc = RC_ERROR
        return False

    def _stop(self, u: str) -> dict:
        """systemctl stop, once more if that fails, then is-active: confirmed when inactive or failed."""
        io = self.io
        code, text = self._safe(lambda: io.systemctl("stop", u), (1, "raised"))
        if code != 0:
            code, text = self._safe(lambda: io.systemctl("stop", u), (1, "raised"))  # once more
        word = _word(self._safe(lambda: io.systemctl("is-active", u), (1, "unknown"))[1])
        return {"rc": code, "state_after": word, "confirmed": word in ("inactive", "failed"), "message": text}

    def timer_units(self, timer: str) -> list[str] | None:
        """The units a backstop timer stops: from its service's command line, else from its description."""
        service = timer[:-len(".timer")] + ".service"
        code, text = self._safe(lambda: self.io.systemctl("show", "-p", "ExecStart", "-p", "Description", service),
                                (1, ""))
        kv = parse_show(text) if code == 0 else {}
        for key in ("ExecStart", "Description"):
            units = stop_targets(kv.get(key))
            if units is not None:
                return units
        return None

    def settle_leftovers(self) -> bool:
        """Backstop timers left by earlier runs. Their runs have ended, since preflight() refuses while another run
        is alive. A timer still waiting would stop its units at its time, maybe during this run: that is done now,
        then the timer is cancelled. A timer that fired already is only cleared. False when a unit can't be
        confirmed stopped, a timer's units can't be read or a timer can't be cancelled: then nothing may start,
        and a timer whose units may still run stays armed."""
        code, text = self._safe(lambda: self.io.systemctl(
            "list-units", "--all", "--plain", "--no-legend", "--full", BACKSTOP_PREFIX + "*.timer"), (1, "raised"))
        if code != 0:
            self.warnings.append(f"the backstop timers left by earlier runs could not be listed ({text}): one of "
                                 "them may still fire during this run")
            return True
        ok = True
        for line in text.splitlines():
            words = line.split()
            if words and not words[0][0].isalnum():  # a status mark, such as systemd's dot for a failed unit
                words = words[1:]
            if not words or not (words[0].startswith(BACKSTOP_PREFIX) and words[0].endswith(".timer")):
                continue
            name, state = words[0], (words[3] if len(words) > 3 else "unknown")
            rec: dict = {"timer": name, "state": state, "units": None, "stops": {}, "cancelled": False}
            self.leftovers.append(rec)
            if state not in ("elapsed", "dead", "failed"):  # still waiting (or firing): do its job now
                rec["units"] = units = self.timer_units(name)
                if units is None:
                    rec["note"] = "the units it stops could not be read, so it was left armed"
                    self.warnings.append(f"the leftover backstop {name} was left armed: the units it stops could not "
                                         "be read. Nothing was started; stop it and its units by hand")
                    ok = False
                    continue
                for u in _stop_order(units):
                    rec["stops"][u] = self._stop(u)
                bad = [u for u, s in rec["stops"].items() if not s["confirmed"]]
                if bad:
                    rec["note"] = f"left armed: {', '.join(bad)} could not be confirmed stopped"
                    self.warnings.append(f"{', '.join(bad)}, left by an earlier run, could not be confirmed stopped: "
                                         f"its backstop {name} stays armed, and nothing was started. Stop "
                                         f"{', '.join(bad)} by hand")
                    ok = False
                    continue
            c, t = self._safe(lambda name=name: self.io.systemctl("stop", name), (1, "raised"))
            rec["cancelled"] = c == 0
            if rec["units"] is None:  # it fired already: clearing it is tidying, it can't stop anything later
                rec["note"] = ("it had fired already, so only the timer was cleared" if c == 0
                               else f"it had fired already; it could not be cleared ({t})")
            elif c == 0:
                rec["note"] = "its run had ended: its units were stopped, as it would have done, then it was cancelled"
            else:
                rec["note"] = f"its run had ended: its units were stopped, but it could not be cancelled ({t})"
                self.warnings.append(f"the leftover backstop {name} could not be cancelled ({t}): it could stop the "
                                     "units during this run, so nothing was started")
                ok = False
        if any(x["stops"] for x in self.leftovers):  # some units were stopped: read their state again
            self.before_leftovers = dict(self.before)
            self.read_before()
        return ok

    def arm_backstop(self) -> None:
        will = [u for u in self.watch if not _running(self.before.get(u, "unknown"))]
        name = f"{BACKSTOP_PREFIX}{os.getpid()}"
        secs = int(STATE_WAIT_S + self.args.warmup + self.args.seconds + BACKSTOP_SLACK_S)
        desc = f"iro acceptance backstop, pid {os.getpid()}: systemctl --user stop {' '.join(will)}"
        code, text = self._safe(lambda: self.io.systemd_run(
            f"--unit={name}", f"--on-active={secs}s", f"--description={desc}", "--collect",
            "systemctl", "--user", "stop", *will), (1, "raised"))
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
        if self.stopped != "refused":  # a refusal started nothing, so nothing is ours to stop
            self._stop_ours()
        for w in self.warnings:  # after the stops: a failing print (hung-up terminal) must not abort them
            _say("WARNING: " + w)

    def _stop_ours(self) -> None:
        io = self.io
        r = self.take()  # the guard once more, on every exit
        self.sensors.append(r)
        if r.get("temp_c") is not None and r["temp_c"] >= self.args.max_temp and self.guard is None:
            self.guard = {"reason": f"temperature reached {self.args.max_temp:g} C at the end of the run",
                          "temp_c": r["temp_c"], "at_mono": r["mono"]}
            if self.stopped is None:
                self.stopped, self.rc = "temperature", RC_GUARD
        cand = list(self.started)  # only units that were not running before the start
        guard_fired = self.stopped in ("temperature", "temperature-unreadable") or self.guard is not None
        for u in self.watch:
            word = _word(self._safe(lambda u=u: io.systemctl("is-active", u), (1, "unknown"))[1])
            new = _running(word) and not _running(self.before.get(u, "unknown"))
            if u not in cand and ((new and not self.args.no_start) or (guard_fired and _running(word))):
                cand.append(u)
        for u in _stop_order(cand):
            self.stops[u] = st = self._stop(u)
            if not st["confirmed"]:
                self.warnings.append(f"{u} could not be confirmed stopped (is-active says {st['state_after']!r}): "
                                     "stop it by hand")
                self.rc = RC_ERROR
        if self.backstop.get("armed"):
            if all(st["confirmed"] for st in self.stops.values()):
                code, text = self._safe(lambda: io.systemctl("stop", self.backstop["unit"] + ".timer"), (1, "raised"))
                self.backstop["cancelled"] = code == 0
                self.backstop["note"] += "; cancelled" if code == 0 else f"; NOT cancelled ({text})"
                if code != 0:
                    self.warnings.append("the backstop timer could not be cancelled; it will run `systemctl --user "
                                         "stop` later (harmless if the units are already stopped)")
            else:
                self.backstop["cancelled"] = False
                self.backstop["note"] += "; left ARMED because a stop was not confirmed"
                self.warnings.append(f"the backstop timer {self.backstop['unit']}.timer was left armed: it will try "
                                     "to stop the units again at its time")

    # -- the report
    def report(self, conditions: dict) -> dict:
        a = self.args
        t0 = self.t0 if self.t0 is not None else self.t_begin
        for r in self.sensors:
            r["t"] = round(r.pop("mono") - t0, 3)
        if self.guard:  # the same clock as the sensors and samples
            self.guard["at_s"] = round(self.guard.pop("at_mono") - t0, 3)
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
        seen, have = 0, False
        for r in self.sensors:
            if r.get("throttled") is not None:
                seen, have = seen | r["throttled"], True
        new = seen & ~(flags0 or 0) if have and flags0 is not None else None
        span = (scored[-1]["t"] - a.warmup) if scored else 0.0
        pol = [s["t"] for s in self.samples]
        e = self.first_state or {}
        report = {
            "conditions": conditions, "stopped": self.stopped, "error": self.error, "rc": self.rc,
            "passed": self.rc == RC_PASS, "scored_s": max(0.0, round(span, 1)), "guard": self.guard,
            "warnings": self.warnings, "started": self.started, "stops": self.stops, "backstop": self.backstop,
            "units_before": self.before, "units_before_leftovers": self.before_leftovers,
            "before_start": {"temp_c": self.pre.get("temp_c"), "clock_khz": self.pre.get("clock_khz"),
                             "throttled_hex": None if flags0 is None else hex(flags0),
                             "throttled_decoded": decode_throttle(flags0), "ext5v": self.pre.get("ext5v")},
            "edgewatch": {"source": e.get("source"), "detector": e.get("detector"), "classifier": e.get("classifier"),
                          "vlm": e.get("vlm"), "settings": e.get("settings"),
                          # what the camera really gave (edgewatch reads it back), and the picture tracking used
                          "camera_mode": e.get("camera_mode"),
                          "frame_size": next((s.get("frame_size") for s in reversed(self.samples)
                                              if s.get("frame_size")), e.get("frame_size")),
                          "profile": e.get("profile", "not in /state (see IRO_EMOTION_CONFIG in ~/.config/iro/iro.env)")}
            if e else {},
            "clock_zero": ("the first /state answer (the start of the warm-up)" if self.t0 is not None
                           else "the start of the run (/state never answered)"),
            "leftover_backstops": self.leftovers, "late_means": LATE_MEANS, "frame_age_means": FRAME_AGE_MEANS,
            "laya_ready": ("not measured (iro-body is not among the units)" if "iro-body" not in self.units
                           else f"{self.laya_ready_s} s after the eyes answered" if self.laya_ready_s is not None
                           else (self.laya_note or "not ready")),
            "laya_ready_s": self.laya_ready_s,
            "polling": {"asked_hz": a.poll_hz, "polls": self.polls, "missed": self.missed,
                        "achieved_hz": (len(pol) - 1) / (pol[-1] - pol[0]) if len(pol) >= 2 and pol[-1] > pol[0] else None},
            "temp_max_whole_run_c": max(temps) if temps else None,
            "throttled_new_hex": None if new is None else hex(new), "throttled_new_decoded": decode_throttle(new),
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

    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    orig = {s: signal.getsignal(s) for s in sigs}

    def on_signal(signum, frame):
        for s in sigs:  # a second signal must not interrupt the cleanup that follows
            try:
                signal.signal(s, signal.SIG_IGN)
            except BaseException:  # noqa: BLE001
                pass
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise Terminated(signal.Signals(signum).name)

    for s in sigs:
        if orig[s] == signal.SIG_IGN:
            continue  # started with nohup (or in the background): leave it alone
        try:
            signal.signal(s, on_signal)
        except (ValueError, OSError):  # not the main thread
            pass
    try:
        try:
            if r.preflight():
                r.pre["ext5v"] = r._safe(io.ext5v) if hasattr(io, "ext5v") else None
                if not args.no_start and not r.settle_leftovers():
                    r.stopped, r.rc = "refused", RC_ERROR
                    r.error = "an earlier run's leftover backstop could not be dealt with (see the warnings)"
                else:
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
        for s in sigs:  # nothing may cut the stops short
            try:
                signal.signal(s, signal.SIG_IGN)
            except BaseException:  # noqa: BLE001
                pass
        try:
            try:
                r.finish()
            except BaseException as e:  # noqa: BLE001 - report it, keep going
                r.error = (r.error + "; " if r.error else "") + f"cleanup failed: {type(e).__name__}: {e}"
                r.rc = RC_ERROR
                r.warnings.append(f"cleanup failed ({e}): check `systemctl --user list-units 'iro-*'`")
        finally:
            for s in sigs:
                try:
                    signal.signal(s, orig[s])
                except Exception:  # noqa: BLE001
                    pass

    report = r.report(conditions)
    try:
        _write_report(out, report, r.samples, r.sensors)
    except OSError as e:
        _say(f"could not write the whole report to {out}: {e}")
    _say(f"acceptance: {_headline(report)}; report in {out}", err=False)
    return report["rc"]
