"""python -m iro acceptance: a short, timed run on the robot, with a temperature guard.

It starts the systemd user units (unless --no-start), polls edgewatch's /state, reads the sensors, and stops
the units it started when the run ends, however it ends. At --max-temp it stops them early.
The Pi 5 has no cooler yet, so the runs are short (spec D16, D17).

Nothing here touches /proc, /sys or the network at import time: only the real IO object's methods do, so
the module imports and its tests run on Windows.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_UNITS = ["iro-perception", "iro-body"]
STATE_WAIT_S = 90.0
SENSOR_EVERY_S = 1.0
MAX_MISSES = 5  # /state not answering this many polls in a row ends the run

# Criteria (spec D16)
FPS_TOLERANCE = 0.10
FRAME_AGE_P95_MAX = 0.2
PERSON_AGE_MAX = 1.0
DROPPED_MAX = 0

RC_PASS, RC_FAIL, RC_GUARD, RC_ERROR = 0, 1, 2, 3


class RealIO:
    """The robot's side: /state over HTTP, /sys, vcgencmd, /proc and `systemctl --user`."""

    def __init__(self, perception_url: str):
        self.url = perception_url.rstrip("/")

    def now(self) -> float:
        import time

        return time.monotonic()

    def sleep(self, s: float) -> None:
        import time

        time.sleep(s)

    def get_state(self) -> dict | None:
        try:
            with urllib.request.urlopen(self.url + "/state", timeout=2.0) as r:
                data = json.loads(r.read())
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def read_sensors(self) -> dict:
        def num(path: str) -> float | None:
            try:
                return float(Path(path).read_text().strip())
            except (OSError, ValueError):
                return None

        temp = num("/sys/class/thermal/thermal_zone0/temp")
        clock = num("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        throttled = None
        if shutil.which("vcgencmd"):
            try:
                out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
                throttled = int(out.strip().split("=")[1], 16)
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                throttled = None
        return {"temp_c": None if temp is None else temp / 1000.0,
                "clock_khz": clock, "throttled": throttled}

    def systemctl(self, *args: str) -> tuple[int, str]:
        try:
            p = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)
            return p.returncode, (p.stdout + p.stderr).strip()
        except (OSError, subprocess.SubprocessError) as e:
            return 1, str(e)

    def proc(self, pid: int) -> dict | None:
        try:
            fields = {}
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                k, _, v = line.partition(":")
                fields[k] = v.split()[0] if v.split() else ""
            stat = Path(f"/proc/{pid}/stat").read_text()
            rest = stat[stat.rindex(")") + 2:].split()  # fields after the command name; utime is field 14
            ticks = int(rest[11]) + int(rest[12])
            return {"hwm_kb": int(fields["VmHWM"]), "rss_kb": int(fields["VmRSS"]),
                    "cpu_s": ticks / os.sysconf("SC_CLK_TCK")}
        except (OSError, ValueError, KeyError, IndexError):
            return None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _delta(samples: list[dict], key: str) -> float | None:
    vals = [s[key] for s in samples if isinstance(s.get(key), (int, float))]
    return vals[-1] - vals[0] if len(vals) >= 2 else None


def evaluate(samples: list[dict], sensors: list[dict], target_fps: float) -> dict:
    """Score the samples given (the caller drops the warm-up). Samples are /state dicts; sensors are
    {"t", "temp_c", "clock_khz", "throttled", "procs": {unit: {"hwm_kb", "cpu_s"}}}."""
    m: dict = {"samples": len(samples), "sensor_readings": len(sensors), "target_fps": target_fps}

    wall = [s["now_wall"] for s in samples if isinstance(s.get("now_wall"), (int, float))]
    d_frames, d_wall = _delta(samples, "frames"), (wall[-1] - wall[0]) if len(wall) >= 2 else None
    m["fps"] = d_frames / d_wall if d_frames is not None and d_wall else None

    ages = [s["now_wall"] - s["frame_wall"] for s in samples
            if isinstance(s.get("now_wall"), (int, float)) and isinstance(s.get("frame_wall"), (int, float))]
    m["frame_age_p50"], m["frame_age_p95"] = _percentile(ages, 50), _percentile(ages, 95)
    m["frame_age_max"] = max(ages) if ages else None

    persons = [s["person"] for s in samples if isinstance(s.get("person"), dict)]
    p_ages = [p["age_s"] for p in persons if isinstance(p.get("age_s"), (int, float))]
    m["person_age_max"], m["person_age_p95"] = (max(p_ages) if p_ages else None), _percentile(p_ages, 95)
    m["person_errors"] = sum(1 for p in persons if p.get("error"))
    m["person_calls"] = None
    if len(persons) >= 2 and all(isinstance(p.get("calls"), (int, float)) for p in (persons[0], persons[-1])):
        m["person_calls"] = persons[-1]["calls"] - persons[0]["calls"]

    m["dropped"], m["capped"] = _delta(samples, "dropped"), _delta(samples, "capped")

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

    units: dict = {}
    for name in sorted({u for r in sensors for u in r.get("procs", {})}):
        rows = [(r["t"], r["procs"][name]) for r in sensors if r.get("procs", {}).get(name)]
        if not rows:
            continue
        cpu = None
        if len(rows) >= 2 and rows[-1][0] > rows[0][0]:
            cpu = (rows[-1][1]["cpu_s"] - rows[0][1]["cpu_s"]) / (rows[-1][0] - rows[0][0])
        units[name] = {"peak_mb": max(p["hwm_kb"] for _, p in rows) / 1024.0, "cpu_share": cpu}
    m["units"] = units

    def ok(value, test) -> bool:
        return value is not None and bool(test(value))

    criteria = {
        "fps": ok(m["fps"], lambda v: abs(v - target_fps) <= FPS_TOLERANCE * target_fps),
        "frame_age_p95": ok(m["frame_age_p95"], lambda v: v < FRAME_AGE_P95_MAX),
        "person_age": ok(m["person_age_max"], lambda v: v <= PERSON_AGE_MAX),
        "dropped": ok(m["dropped"], lambda v: v <= DROPPED_MAX),
    }
    return {"metrics": m, "criteria": criteria, "passed": all(criteria.values())}


def _write_report(out: Path, report: dict, samples: list[dict], sensors: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8")
    (out / "sensors.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sensors), encoding="utf-8")
    c, m = report["conditions"], report.get("metrics") or {}

    def f(v, spec=".2f"):
        return "n/a" if v is None else format(v, spec)

    lines = [
        "# IRO acceptance run", "",
        "Conditions", "",
        f"- Started: {c['started_utc']}",
        f"- Warm-up (not scored): {c['warmup_s']} s, then {c['seconds']} s scored",
        f"- Units: {', '.join(c['units'])} ({'started by this run' if c['start_units'] else 'left as found, --no-start'})",
        f"- Guard: stop at {c['max_temp_c']} C",
        f"- Poll rate: {c['poll_hz']} Hz",
        f"- Edgewatch: {c['perception_url']}",
        f"- Target fps: {f(m.get('target_fps'), '.0f')}",
        f"- Ended by: {report['stopped'] or 'the end of the run'}"
        + (f" ({report['error']})" if report.get("error") else ""),
        "", f"Result: {'PASS' if report['passed'] else 'FAIL'} (return code {report['rc']})", "",
        "Criteria", "",
    ]
    names = {"fps": f"delivered fps {f(m.get('fps'))} (target +-10%)",
             "frame_age_p95": f"frame age p95 {f(m.get('frame_age_p95'), '.3f')} s (under {FRAME_AGE_P95_MAX})",
             "person_age": f"person age max {f(m.get('person_age_max'))} s (at most {PERSON_AGE_MAX})",
             "dropped": f"dropped frames {f(m.get('dropped'), '.0f')} (none)"}
    for k, label in names.items():
        lines.append(f"- {'pass' if report['criteria'].get(k) else 'FAIL'}: {label}")
    lines += ["", "Other numbers", "",
              f"- Frame age p50 {f(m.get('frame_age_p50'), '.3f')} s, max {f(m.get('frame_age_max'), '.3f')} s",
              f"- Person age p95 {f(m.get('person_age_p95'))} s, errors {m.get('person_errors')}, "
              f"calls {f(m.get('person_calls'), '.0f')}",
              f"- Capped frames {f(m.get('capped'), '.0f')}",
              f"- Temperature max {f(m.get('temp_max_c'), '.1f')} C, mean {f(m.get('temp_mean_c'), '.1f')} C "
              f"(whole run max {f(report.get('temp_max_whole_run_c'), '.1f')} C)",
              f"- ARM clock min {f(m.get('clock_min_mhz'), '.0f')} MHz, mean {f(m.get('clock_mean_mhz'), '.0f')} MHz",
              f"- Throttle flags seen: {m.get('throttled_union') or 'n/a'}"]
    for name, u in (m.get("units") or {}).items():
        share = "n/a" if u["cpu_share"] is None else f"{u['cpu_share'] * 100:.0f}% of a core"
        lines.append(f"- {name}: peak memory {u['peak_mb']:.0f} MB, CPU {share}")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: dict, args, io) -> int:
    units = list(args.units)
    out = Path(args.out) if args.out else Path("runs") / (
        datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-acceptance")
    conditions = {
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": args.seconds, "warmup_s": args.warmup, "max_temp_c": args.max_temp,
        "poll_hz": args.poll_hz, "units": units, "start_units": not args.no_start,
        "perception_url": (cfg.get("perception") or {}).get("url"),
    }
    samples: list[dict] = []
    sensors: list[dict] = []
    started: list[str] = []
    stopped: str | None = None
    error: str | None = None
    rc = RC_ERROR
    target_fps = 15.0
    pids: dict[str, int] = {}

    def read_sensors(t: float) -> dict:
        r = dict(io.read_sensors())
        r["t"] = t
        procs = {}
        for u in units:
            if u not in pids:
                code, text = io.systemctl("show", "-p", "MainPID", "--value", u)
                try:
                    pid = int(text.strip()) if code == 0 else 0
                except ValueError:
                    pid = 0
                if pid:
                    pids[u] = pid
            if u in pids:
                p = io.proc(pids[u])
                if p is None:
                    pids.pop(u, None)  # gone or restarted: look it up again next time
                else:
                    procs[u] = p
        r["procs"] = procs
        sensors.append(r)
        return r

    def too_hot(r: dict) -> bool:
        return r.get("temp_c") is not None and r["temp_c"] >= args.max_temp

    try:
        if not args.no_start:
            for u in units:
                started.append(u)  # before the call: a half-started unit is stopped too
                code, text = io.systemctl("start", u)
                if code != 0:
                    raise RuntimeError(f"could not start {u}: {text}")

        # wait for /state (the sensors and the guard are watched meanwhile)
        t_wait = io.now()
        last_sensor = None
        state = None
        while True:
            state = io.get_state()
            if state is not None:
                break
            if io.now() - t_wait >= STATE_WAIT_S:
                raise RuntimeError(f"/state did not answer within {STATE_WAIT_S:.0f} s")
            if last_sensor is None or io.now() - last_sensor >= SENSOR_EVERY_S - 1e-9:
                last_sensor = io.now()
                # t is negative: these readings are before the run and never scored
                if too_hot(read_sensors(t_wait - last_sensor - 1.0)):
                    stopped, rc = "temperature", RC_GUARD
                    break
            io.sleep(1.0)

        if stopped is None:
            t0 = io.now()
            total = args.warmup + args.seconds
            tick = 1.0 / args.poll_hz
            misses = 0
            last_sensor = None
            while True:
                now = io.now()
                t = now - t0
                if t >= total:
                    break
                if state is None:
                    state = io.get_state()
                if state is None:
                    misses += 1
                    if misses >= MAX_MISSES:
                        stopped, error, rc = "state-lost", f"/state stopped answering ({MAX_MISSES} polls)", RC_ERROR
                        break
                else:
                    misses = 0
                    samples.append({"t": t, "warmup": t < args.warmup, **state})
                    cam = (state.get("settings") or {}).get("camera_fps")
                    if isinstance(cam, (int, float)) and cam > 0:
                        target_fps = float(cam)
                state = None
                if last_sensor is None or now - last_sensor >= SENSOR_EVERY_S - 1e-9:
                    last_sensor = now
                    if too_hot(read_sensors(t)):
                        stopped, rc = "temperature", RC_GUARD
                        break
                io.sleep(tick)
    except KeyboardInterrupt:
        stopped, error, rc = "interrupted", "interrupted (Ctrl+C)", RC_ERROR
    except Exception as e:  # noqa: BLE001 - every failure must still stop the units and write the report
        stopped, error, rc = "error", f"{type(e).__name__}: {e}", RC_ERROR
    finally:
        to_stop = list(started)
        if stopped == "temperature":
            to_stop = list(units)  # the guard stops them even when --no-start left them running
        for u in reversed(to_stop):
            try:
                io.systemctl("stop", u)
            except BaseException as e:  # noqa: BLE001 - keep stopping the others
                error = (error + "; " if error else "") + f"could not stop {u}: {e}"
                rc = RC_ERROR

    scored = [s for s in samples if not s["warmup"]]
    scored_sensors = [r for r in sensors if r["t"] >= args.warmup]
    result = evaluate(scored, scored_sensors, target_fps)
    if stopped is None and error is None:
        rc = RC_PASS if result["passed"] else RC_FAIL
    elif stopped is None:
        rc = RC_ERROR  # a unit could not be stopped
    temps = [r["temp_c"] for r in sensors if r.get("temp_c") is not None]
    report = {"conditions": conditions, "stopped": stopped, "error": error, "rc": rc,
              "temp_max_whole_run_c": max(temps) if temps else None, **result}
    try:
        _write_report(out, report, samples, sensors)
    except OSError as e:
        print(f"could not write the report to {out}: {e}")
    print(f"acceptance: {'PASS' if rc == RC_PASS else 'not passed'} (rc {rc}), report in {out}")
    return rc
