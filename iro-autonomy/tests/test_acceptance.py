"""iro acceptance: scoring, the temperature guard, and that no exit path leaves a started unit running."""
import importlib
import json
import os
import signal
import sys
from types import SimpleNamespace

import pytest

from iro import acceptance

UNITS = ["iro-perception", "iro-body"]


def state_at(t, fps=15.0, age=0.08, person_age=0.6, dropped=0, frames0=0, camera_fps=15, **extra):
    s = {"now_wall": 1000.0 + t, "frame_wall": 1000.0 + t - age, "frames": frames0 + int(round(fps * t)),
         "dropped": dropped, "capped": 0, "fps": fps, "source": "file:demo.mp4",
         "person": {"age_s": min(person_age, 0.1 + t), "calls": int(t), "error": None, "skipped": 0},
         "settings": {"camera_fps": camera_fps}}
    s.update(extra)
    return s


def samples(fps=15.0, age=0.08, person_age=0.6, lost_at_end=0, seconds=120, key="dropped", **kw):
    out = []
    for i in range(seconds * 2 + 1):
        t = i / 2
        s = state_at(t, fps=fps, age=age, person_age=person_age, **kw)
        s[key] = lost_at_end if i == seconds * 2 else 0
        if key == "late":
            s["source"] = "opencv:0"
        out.append(s)
    return out


class FakeIO:
    def __init__(self, state_fn=None, temp_fn=lambda t: 55.0, fail_on_poll=None, state_none_from=None,
                 state_none_until=None, active=None, stop_fail=(), run_fail=False):
        self.t = 0.0
        self.calls = []  # systemctl calls
        self.runs = []  # systemd-run calls
        self.state_fn = state_fn or (lambda t: state_at(t))
        self.temp_fn = temp_fn
        self.polls = 0
        self.fail_on_poll = fail_on_poll
        self.state_none_from = state_none_from
        self.state_none_until = state_none_until
        self.active = {"iro-perception": False, "iro-body": False, "iro-agent": False} | (active or {})
        self.stop_fail = set(stop_fail)
        self.run_fail = run_fail
        self.pids = {"iro-perception": 100, "iro-body": 101}
        self.nrestarts = {"iro-perception": 0, "iro-body": 0}
        self.cgroup_ok = True
        self.proc_raises = False
        self.sensor_raises = lambda t: False
        self.control = lambda t: None
        self.on_stop = None
        self.leftovers = []  # backstop timers left by earlier runs, by name
        self.leftover_state = {}  # their SUB column (default "waiting")
        self.leftover_cmds = {}  # their service's command; default: stop the three units; None: unreadable
        self.others = {}  # other live `iro acceptance` processes, {pid: command line}; None: can't tell
        self.log = []  # systemctl and systemd-run together, in order
        self.cgroup_fails = lambda t: False
        self.throttled = 0x50000

    def acceptance_runs(self):
        return None if self.others is None else dict(self.others)

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def get_state(self):
        self.polls += 1
        if self.fail_on_poll == self.polls:
            raise OSError("boom")
        if self.state_none_from is not None and self.polls >= self.state_none_from:
            return None
        if self.state_none_until is not None and self.t < self.state_none_until:
            return None
        return self.state_fn(self.t)

    def read_sensors(self):
        if self.sensor_raises(self.t):
            raise OSError("no sysfs")
        return {"temp_c": self.temp_fn(self.t), "clock_khz": 2400000.0, "throttled": self.throttled}

    def ext5v(self):
        return 5.1

    def control_state(self):
        return self.control(self.t)

    def systemctl(self, *args):
        self.calls.append(args)
        self.log.append(("systemctl",) + args)
        verb = args[0]
        if verb == "list-units":
            return 0, "\n".join(f"{n} loaded active {self.leftover_state.get(n, 'waiting')} x" for n in self.leftovers)
        if verb == "is-active":
            on = self.active.get(args[1], False)
            return (0, "active") if on else (3, "inactive")
        if verb == "show" and args[-1].startswith(acceptance.BACKSTOP_PREFIX):
            cmd = self.leftover_cmds.get(args[-1][:-len(".service")] + ".timer",
                                         "/usr/bin/systemctl --user stop iro-perception iro-body iro-agent")
            if cmd is None:
                return 0, "ExecStart=\nDescription=something else"
            return 0, (f"ExecStart={{ path=/usr/bin/systemctl ; argv[]={cmd} ; ignore_errors=no ; "
                       f"start_time=[n/a] ; stop_time=[n/a] ; pid=0 ; code=(null) ; status=0/0 }}\nDescription={cmd}")
        if verb == "show":
            u = args[-1]
            return 0, (f"MainPID={self.pids.get(u, 0)}\nNRestarts={self.nrestarts.get(u, 0)}\n"
                       f"ControlGroup=/user.slice/app.slice/{u}.service")
        if verb == "start":
            self.active[args[1]] = True
            if args[1] == "iro-body":
                self.active["iro-perception"] = True  # Wants=
            return 0, ""
        if verb == "stop":
            if self.on_stop:
                self.on_stop(args[1])
            if args[1] in self.stop_fail:
                return 1, "Failed to stop unit: timed out"
            self.active[args[1]] = False
            return 0, ""
        return 0, ""

    def systemd_run(self, *args):
        self.runs.append(args)
        self.log.append(("systemd-run",) + args)
        return (1, "no dbus") if self.run_fail else (0, "Running timer")

    def proc(self, pid):
        if self.proc_raises:
            raise OSError("gone")
        return {"hwm_kb": 100 * 1024, "rss_kb": 90 * 1024, "cpu_s": self.t * 0.25}

    def cgroup(self, path):
        if not self.cgroup_ok or self.cgroup_fails(self.t):
            return None
        return {"cpu_s": self.t * 0.5, "peak_kb": 200 * 1024, "rss_kb": 150 * 1024}

    def of(self, verb):
        return [c[1] for c in self.calls if c[0] == verb and not c[1].endswith(".timer")]


def make_args(tmp_path, **kw):
    d = dict(seconds=20.0, warmup=5.0, max_temp=85.0, poll_hz=2.0, units=list(UNITS), no_start=False,
             out=str(tmp_path / "out"), note=None)
    d.update(kw)
    return SimpleNamespace(**d)


CFG = {"perception": {"url": "http://127.0.0.1:8765"}}


def report(tmp_path):
    return json.loads((tmp_path / "out" / "report.json").read_text())


def readme(tmp_path):
    return (tmp_path / "out" / "README.md").read_text()


# ------------------------------------------------------------------ parsers

def test_parse_proc_stat_with_awkward_names():
    # utime 7, stime 3 are fields 14 and 15; the name holds a space and ')'
    tail = "S 1 2 3 4 5 6 7 8 9 10 7 3 0 0 20 0 1"
    assert acceptance.parse_proc_stat(f"123 (a) b) {tail}") == 10
    assert acceptance.parse_proc_stat(f"123 (python3) {tail}") == 10
    assert acceptance.parse_proc_stat("garbage") is None


def test_parse_cgroup_and_status_text():
    assert acceptance.parse_cpu_stat("usage_usec 2500000\nuser_usec 1\n") == 2.5
    assert acceptance.parse_cpu_stat("nothing") is None
    assert acceptance.parse_memory_peak("123456789\n") == 123456789
    assert acceptance.parse_memory_peak("max") is None
    assert acceptance.parse_status("Name:\tx\nVmHWM:\t  2048 kB\nVmRSS:\t1024 kB\n") == {"VmHWM": 2048, "VmRSS": 1024}
    assert acceptance.parse_show("MainPID=42\nNRestarts=1\nControlGroup=/a/b.service") == {
        "MainPID": "42", "NRestarts": "1", "ControlGroup": "/a/b.service"}
    assert acceptance.parse_throttled("throttled=0x50005\n") == 0x50005
    assert acceptance.parse_throttled("") is None
    assert acceptance.decode_throttle(0x50005) == [
        "under-voltage", "throttled", "under-voltage has occurred", "throttling has occurred"]


# ------------------------------------------------------------------ evaluate

def test_evaluate_pass():
    r = acceptance.evaluate(samples(), ROWS(), 15.0)
    m = r["metrics"]
    assert m["fps"] == pytest.approx(15.0, abs=0.1)
    assert m["frame_age_p95"] == pytest.approx(0.08, abs=1e-6)
    assert m["person_age_max"] == 0.6
    assert m["dropped"] == 0 and m["frames_lost"] == 0 and m["frames_lost_counter"] == "dropped"
    assert all(r["criteria"].values()) and r["criteria_passed"]


@pytest.mark.parametrize("kw,failing", [
    ({"fps": 12.0}, "fps"),
    ({"age": 0.25}, "frame_age_p95"),
    ({"person_age": 1.4}, "person_age"),
    ({"lost_at_end": 3}, "frames_lost"),
])
def test_evaluate_fails_each_criterion(kw, failing):
    r = acceptance.evaluate(samples(**kw), ROWS(), 15.0)
    assert not r["criteria_passed"]
    assert [k for k, ok in r["criteria"].items() if not ok] == [failing]


def test_evaluate_live_camera_scores_late_frames():
    ok = acceptance.evaluate(samples(key="late"), ROWS(), 15.0)
    assert ok["criteria_passed"] and ok["metrics"]["frames_lost_counter"] == "late"
    bad = acceptance.evaluate(samples(key="late", lost_at_end=2), ROWS(), 15.0)
    assert bad["criteria"]["frames_lost"] is False and bad["metrics"]["frames_lost"] == 2


def test_evaluate_live_camera_without_late_counter_is_not_measured():
    live = samples()
    for s in live:
        s["source"] = "opencv:0"
    r = acceptance.evaluate(live, [], 15.0)
    assert r["metrics"]["frames_lost"] is None and r["criteria"]["frames_lost"] is False


def test_evaluate_no_samples_fails():
    assert not acceptance.evaluate([], [], 15.0)["criteria_passed"]


def row(t, pid=7, cpu=None, peak=100, nr=0):
    return {"t": t, "temp_c": 60.0 + t, "clock_khz": 2400000.0 - t * 1000, "throttled": 0x1 if t == 1 else 0x50000,
            "procs": {"iro-body": {"cpu_s": 0.25 * t if cpu is None else cpu, "pid": pid, "nrestarts": nr,
                                   "scope": "whole unit (cgroup)",
                                   "mem_kb": {acceptance.MEM_PEAK: 1024 * (peak + t), acceptance.MEM_RSS: 1024 * 50}}}}


def ROWS():
    return [row(t) for t in range(11)]


def test_evaluate_without_unit_numbers_restarts_are_not_measured():
    r = acceptance.evaluate(samples(), [], 15.0)
    assert r["metrics"]["restarts_measured"] is False and r["criteria"]["no_restarts"] is False
    assert not r["criteria_passed"]


def test_one_restart_counts_once():
    # the pid, NRestarts and the CPU counter all show the same restart at t=5
    rows = [row(t) for t in range(5)] + [row(t, pid=8, nr=1, cpu=0.1 * t) for t in range(5, 8)]
    assert acceptance.evaluate(samples(), rows, 15.0)["metrics"]["restarts"]["iro-body"] == 1


def test_evaluate_units_and_sensors():
    m = acceptance.evaluate(samples(), [row(t) for t in range(11)], 15.0)["metrics"]
    assert m["temp_max_c"] == 70.0 and m["throttled_union"] == "0x50001"
    assert m["units"]["iro-body"]["memory_mb"] == {acceptance.MEM_PEAK: 110.0, acceptance.MEM_RSS: 50.0}
    assert m["units"]["iro-body"]["cpu_share"] == pytest.approx(0.25)
    assert m["restarts"]["iro-body"] == 0


def test_evaluate_a_restarted_unit_is_not_a_pass():
    rows = [row(t) for t in range(5)] + [row(t, pid=8) for t in range(5, 8)]
    r = acceptance.evaluate(samples(), rows, 15.0)
    assert r["metrics"]["restarts"]["iro-body"] == 1 and r["criteria"]["no_restarts"] is False
    r = acceptance.evaluate(samples(), [row(0), row(1, nr=0), row(2, nr=1)], 15.0)
    assert r["metrics"]["restarts"]["iro-body"] == 1


def test_evaluate_edgewatch_counters_going_backwards_is_a_restart():
    s = samples()
    for i, x in enumerate(s[100:], 100):
        x["frames"] = x["frames"] - 1000  # edgewatch restarted at sample 100
    r = acceptance.evaluate(s, [], 15.0)
    assert r["metrics"]["restarts"]["edgewatch"] == 1 and not r["criteria_passed"]


# ------------------------------------------------------------------ run: the ordinary ends

def test_run_pass(tmp_path):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert io.of("start") == UNITS
    assert sorted(io.of("stop")) == sorted(UNITS)
    out = tmp_path / "out"
    for name in ("report.json", "README.md", "samples.jsonl", "sensors.jsonl"):
        assert (out / name).exists()
    r = report(tmp_path)
    assert r["passed"] is True and r["criteria_passed"] is True and r["rc"] == 0
    assert r["scored_s"] == pytest.approx(20.0, abs=1.0)
    assert readme(tmp_path).startswith("# IRO acceptance run")
    assert "Result: PASS" in readme(tmp_path)
    # the whole unit's numbers (the cgroup), not only the main process
    assert r["metrics"]["units"]["iro-body"]["scope"] == "whole unit (cgroup)"
    assert r["metrics"]["units"]["iro-body"]["memory_mb"] == {acceptance.MEM_PEAK: 200.0, acceptance.MEM_RSS: 150.0}
    assert "late means" in readme(tmp_path).lower() and "1.5 frame periods" in readme(tmp_path)
    assert r["metrics"]["units"]["iro-body"]["cpu_share"] == pytest.approx(0.5, abs=0.02)


def test_run_falls_back_to_the_main_process(tmp_path):
    io = FakeIO()
    io.cgroup_ok = False
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    u = report(tmp_path)["metrics"]["units"]["iro-body"]
    assert u["scope"] == "main process only" and u["memory_mb"] == {acceptance.MEM_HWM: 100.0}
    assert "main process only" in readme(tmp_path)


def test_run_fail_returns_1(tmp_path):
    io = FakeIO(state_fn=lambda t: state_at(t, fps=10.0))
    assert acceptance.run(CFG, make_args(tmp_path), io) == 1
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert "Result: FAIL" in readme(tmp_path) and report(tmp_path)["passed"] is False


def test_sample_time_is_the_run_time_not_edgewatchs(tmp_path):
    io = FakeIO(state_fn=lambda t: {**state_at(t), "t": 99999.0})
    acceptance.run(CFG, make_args(tmp_path), io)
    rows = [json.loads(x) for x in (tmp_path / "out" / "samples.jsonl").read_text().splitlines()]
    assert max(x["t"] for x in rows) < 30


def test_sensor_times_are_on_the_run_clock(tmp_path):
    io = FakeIO(state_none_until=3.0)  # /state comes up after 3 s
    acceptance.run(CFG, make_args(tmp_path), io)
    ts = [json.loads(x)["t"] for x in (tmp_path / "out" / "sensors.jsonl").read_text().splitlines()]
    assert min(ts) < 0 and ts == sorted(ts)


def test_poll_rate_and_missed_polls_are_reported(tmp_path):
    io = FakeIO()
    acceptance.run(CFG, make_args(tmp_path), io)
    p = report(tmp_path)["polling"]
    assert p["achieved_hz"] == pytest.approx(2.0, abs=0.05) and p["missed"] == 0


def test_warmup_not_scored(tmp_path):
    def state(t):  # 40 frames dropped in the warm-up only; the scored part is clean
        s = state_at(t)
        s["dropped"] = 40 if t >= 2 else 0
        return s

    io = FakeIO(state_fn=state)
    assert acceptance.run(CFG, make_args(tmp_path, seconds=20.0, warmup=10.0), io) == 0
    assert report(tmp_path)["metrics"]["dropped"] == 0
    rows = [json.loads(x) for x in (tmp_path / "out" / "samples.jsonl").read_text().splitlines()]
    assert any(x["warmup"] for x in rows) and any(not x["warmup"] for x in rows)


def test_a_restart_during_the_run_is_not_a_pass(tmp_path):
    io = FakeIO()
    seen = {"n": 0}
    real = io.systemctl

    def systemctl(*args):
        if args[0] == "show" and args[-1] == "iro-body" and io.t > 12:
            io.pids["iro-body"] = 555  # Restart=always brought it back with a new pid
        return real(*args)

    io.systemctl = systemctl
    rc = acceptance.run(CFG, make_args(tmp_path, seconds=30.0), io)
    assert rc == 1 and report(tmp_path)["metrics"]["restarts"]["iro-body"] >= 1


def test_note_and_conditions_before_start(tmp_path):
    io = FakeIO(state_fn=lambda t: state_at(t, detector="yunet", classifier="ferplus"))
    acceptance.run(CFG, make_args(tmp_path, note="no cooler, phone charger"), io)
    r = report(tmp_path)
    assert r["conditions"]["note"] == "no cooler, phone charger"
    assert r["before_start"]["temp_c"] == 55.0 and r["before_start"]["throttled_decoded"]
    assert r["before_start"]["ext5v"] == 5.1 and "5.10 V" in readme(tmp_path)
    assert r["units_before"]["iro-body"] == "inactive"
    assert r["edgewatch"]["detector"] == "yunet" and r["edgewatch"]["source"] == "file:demo.mp4"
    assert "not in /state" in r["edgewatch"]["profile"]
    assert r["throttled_new_hex"] == "0x0"  # the flags at the start are not new
    text = readme(tmp_path)
    assert text.index("Before the start") < text.index("Criteria") and "phone charger" in text


def test_new_throttle_flags_are_listed(tmp_path):
    class Hot(FakeIO):
        def read_sensors(self):
            r = super().read_sensors()
            r["throttled"] = 0x0 if self.t < 10 else 0x5
            return r

    acceptance.run(CFG, make_args(tmp_path), Hot())
    r = report(tmp_path)
    assert r["throttled_new_hex"] == "0x5" and "under-voltage" in r["throttled_new_decoded"]


def test_laya_ready_is_recorded_without_blocking(tmp_path):
    io = FakeIO()
    io.control = lambda t: {"decider": {"enabled": True, "running": t >= 8}}
    acceptance.run(CFG, make_args(tmp_path), io)
    assert 7 <= report(tmp_path)["laya_ready_s"] <= 10
    io = FakeIO()
    acceptance.run(CFG, make_args(tmp_path), io)
    assert report(tmp_path)["laya_ready"] == "not ready"


# ------------------------------------------------------------------ the guard

def test_guard_stops_units(tmp_path):
    io = FakeIO(temp_fn=lambda t: 85.1 if t >= 30 else 60.0)
    rc = acceptance.run(CFG, make_args(tmp_path, seconds=120.0, warmup=20.0), io)
    assert rc == 2
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert io.t < 40  # ended early
    r = report(tmp_path)
    assert r["stopped"] == "temperature"
    assert r["passed"] is False and r["rc"] == 2
    assert r["guard"]["temp_c"] == 85.1 and r["guard"]["at_s"] == pytest.approx(30, abs=1)
    assert r["scored_s"] == pytest.approx(10, abs=1.5)
    text = readme(tmp_path)
    assert "Result: NOT PASSED (return code 2)" in text and "85.1 C" in text
    assert "Result: PASS" not in text
    assert "10 s of 120 s scored" in text or "9 s of 120 s scored" in text or "11 s of 120 s scored" in text


def test_guard_during_the_wait_for_state(tmp_path):
    io = FakeIO(temp_fn=lambda t: 90.0 if t >= 3 else 60.0, state_none_until=1000)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 2
    assert sorted(io.of("stop")) == sorted(UNITS) and report(tmp_path)["stopped"] == "temperature"
    assert io.t < 10


def test_guard_when_state_is_lost_is_still_checked(tmp_path):
    io = FakeIO(state_none_from=6, temp_fn=lambda t: 86.0 if t >= 3 else 60.0)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 2  # not 3: the guard is checked before the misses
    assert report(tmp_path)["stopped"] == "temperature"


def test_unreadable_temperature_before_the_start_refuses(tmp_path):
    io = FakeIO(temp_fn=lambda t: None)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.of("start") == [] and io.runs == []
    assert report(tmp_path)["stopped"] == "refused" and "cannot be read" in report(tmp_path)["error"]


def test_too_hot_before_the_start_refuses(tmp_path):
    io = FakeIO(temp_fn=lambda t: 85.0)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.of("start") == [] and io.of("stop") == []
    assert "already at 85.0 C" in report(tmp_path)["error"]


def test_three_unreadable_readings_in_a_row_are_a_guard_stop(tmp_path):
    io = FakeIO()
    io.sensor_raises = lambda t: t >= 10  # from t=10 the sensors raise
    assert acceptance.run(CFG, make_args(tmp_path), io) == 2
    assert report(tmp_path)["stopped"] == "temperature-unreadable"
    assert sorted(io.of("stop")) == sorted(UNITS)


def test_one_unreadable_reading_is_tolerated(tmp_path):
    io = FakeIO()
    io.sensor_raises = lambda t: 10 <= t < 11
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0


def test_proc_and_cgroup_raising_does_not_end_the_run(tmp_path):
    io = FakeIO()
    io.cgroup_ok = False
    io.proc_raises = True
    # no unit numbers at all: the run goes on and stops the units, but "no restarts" is not measured
    assert acceptance.run(CFG, make_args(tmp_path), io) == 1
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert "not measured: no restarts" in readme(tmp_path)


def test_no_start_guard_still_stops(tmp_path):
    io = FakeIO(temp_fn=lambda t: 90.0 if t > 2 else 60.0, active={"iro-perception": True, "iro-body": True})
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 2
    assert sorted(io.of("stop")) == sorted(UNITS)


# ------------------------------------------------------------------ every exit stops what was started

def test_units_stopped_on_error(tmp_path):
    io = FakeIO(fail_on_poll=5)
    rc = acceptance.run(CFG, make_args(tmp_path), io)
    assert rc == 3
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert report(tmp_path)["stopped"] == "error" and io.polls >= 5


def test_units_stopped_on_keyboard_interrupt(tmp_path):
    io = FakeIO()

    def interrupt():
        raise KeyboardInterrupt

    io.get_state = interrupt
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert report(tmp_path)["stopped"] == "interrupted"


def test_units_stopped_when_state_vanishes(tmp_path):
    io = FakeIO(state_none_from=6)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert sorted(io.of("stop")) == sorted(UNITS)
    r = report(tmp_path)
    assert r["stopped"] == "state-lost" and r["polling"]["missed"] == 5


def test_state_never_up_stops_units(tmp_path):
    io = FakeIO(state_none_from=1)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert 89 <= io.t <= 95


def test_failed_start_stops_what_was_started(tmp_path):
    io = FakeIO()
    real = io.systemctl

    def systemctl(*args):
        if args == ("start", "iro-body"):
            io.calls.append(args)
            return 1, "no such unit"
        return real(*args)

    io.systemctl = systemctl
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert "iro-perception" in io.of("stop")


def test_no_start_leaves_units(tmp_path):
    io = FakeIO(active={"iro-perception": True, "iro-body": True})
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 0
    assert io.of("start") == [] and io.of("stop") == [] and io.runs == []


def test_no_start_error_leaves_units(tmp_path):
    io = FakeIO(fail_on_poll=3, active={"iro-perception": True, "iro-body": True})
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 3
    assert io.of("stop") == []


def test_a_unit_pulled_in_by_wants_is_stopped_too(tmp_path):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path, units=["iro-body"]), io) == 0
    assert io.of("start") == ["iro-body"]
    assert sorted(io.of("stop")) == ["iro-body", "iro-perception"]
    assert io.active["iro-perception"] is False


def test_a_unit_that_was_already_running_is_left_running(tmp_path):
    io = FakeIO(active={"iro-body": True})
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert io.of("start") == ["iro-perception"] and io.of("stop") == ["iro-perception"]
    assert io.active["iro-body"] is True
    assert report(tmp_path)["started"] == ["iro-perception"]


def test_a_failing_stop_is_retried_confirmed_and_reported(tmp_path, capsys):
    io = FakeIO(stop_fail={"iro-body"})
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.of("stop").count("iro-body") == 2  # tried twice
    assert "iro-perception" in io.of("stop") and io.active["iro-perception"] is False
    r = report(tmp_path)
    assert r["stops"]["iro-body"]["confirmed"] is False and r["stops"]["iro-perception"]["confirmed"] is True
    text = readme(tmp_path)
    assert text.splitlines()[2] == "WARNING" and "iro-body could not be confirmed stopped" in text
    assert "iro-body could not be confirmed stopped" in capsys.readouterr().err


def test_a_stop_that_works_on_the_retry_is_fine(tmp_path):
    io = FakeIO()
    real = io.systemctl
    fails = {"n": 0}

    def systemctl(*args):
        if args == ("stop", "iro-body") and fails["n"] == 0:
            fails["n"] += 1
            io.calls.append(args)
            return 1, "busy"
        return real(*args)

    io.systemctl = systemctl
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert report(tmp_path)["stops"]["iro-body"]["confirmed"] is True


# ------------------------------------------------------------------ signals

@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_sigterm_and_sighup_run_the_cleanup(tmp_path, name):
    sig = getattr(signal, name, None)
    if sig is None:
        pytest.skip(f"no {name} on this platform")
    io = FakeIO()
    before = signal.getsignal(sig)
    real = io.get_state

    def get_state():
        if io.polls == 4:
            signal.raise_signal(sig)
        return real()

    io.get_state = get_state
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert sorted(io.of("stop")) == sorted(UNITS)
    r = report(tmp_path)
    assert r["stopped"] == "signal" and name in r["error"]
    assert signal.getsignal(sig) == before  # handlers restored


def test_signals_are_ignored_while_the_units_stop(tmp_path):
    io = FakeIO()
    seen = {}

    def on_stop(unit):
        seen[unit] = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    io.on_stop = on_stop
    before = signal.getsignal(signal.SIGINT)
    acceptance.run(CFG, make_args(tmp_path), io)
    assert seen and all(h == signal.SIG_IGN for d in seen.values() for h in d.values())
    assert signal.getsignal(signal.SIGINT) == before


def test_systemctl_runs_in_its_own_session(monkeypatch):
    got = []

    def fake_run(argv, **kw):
        got.append((argv, kw))
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(acceptance.subprocess, "run", fake_run)
    monkeypatch.setattr(acceptance, "_POSIX", True)
    io = acceptance.RealIO("http://127.0.0.1:8765")
    assert io.systemctl("stop", "iro-body") == (0, "ok")
    assert got[0][0] == ["systemctl", "--user", "stop", "iro-body"]
    assert got[0][1]["start_new_session"] is True and got[0][1]["timeout"] == 60
    io.systemctl("show", "-p", "MainPID", "iro-body")
    assert got[1][1]["timeout"] == 5 and got[1][1]["errors"] == "replace"


# ------------------------------------------------------------------ the backstop timer

def test_backstop_is_armed_before_the_start_and_cancelled(tmp_path):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    (args,) = io.runs
    name = f"iro-acceptance-backstop-{os.getpid()}"
    assert f"--unit={name}" in args and f"--on-active={int(90 + 5 + 20 + 120)}s" in args
    assert args[args.index("systemctl"):] == ("systemctl", "--user", "stop", "iro-perception", "iro-body", "iro-agent")
    assert ("stop", name + ".timer") in io.calls
    b = report(tmp_path)["backstop"]
    assert b["armed"] and b["cancelled"] and "cancelled" in readme(tmp_path)


def test_backstop_is_cancelled_after_an_error_too(tmp_path):
    io = FakeIO(fail_on_poll=5)
    acceptance.run(CFG, make_args(tmp_path), io)
    assert ("stop", f"iro-acceptance-backstop-{os.getpid()}.timer") in io.calls


def test_backstop_that_cannot_be_armed_is_a_warning_not_a_stop(tmp_path):
    io = FakeIO(run_fail=True)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    r = report(tmp_path)
    assert r["backstop"]["armed"] is False and any("backstop" in w for w in r["warnings"])
    assert not any(c[0] == "stop" and c[1].endswith(".timer") for c in io.calls)


def test_backstop_only_lists_units_that_were_not_running(tmp_path):
    io = FakeIO(active={"iro-body": True})
    acceptance.run(CFG, make_args(tmp_path), io)
    assert io.runs[0][io.runs[0].index("systemctl"):] == ("systemctl", "--user", "stop", "iro-perception", "iro-agent")


# ------------------------------------------------------------------ arguments, reports that must survive

@pytest.mark.parametrize("kw", [{"poll_hz": 0}, {"seconds": 0}, {"warmup": -1}, {"max_temp": 120}, {"max_temp": 10},
                                {"units": []}, {"units": ["a b; rm"]}])
def test_bad_arguments_start_nothing(tmp_path, kw, capsys):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path, **kw), io) == 3
    assert io.calls == [] and io.runs == [] and io.polls == 0
    assert "acceptance:" in capsys.readouterr().err


def test_a_failure_in_evaluate_still_leaves_a_report(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ValueError("bad numbers")

    monkeypatch.setattr(acceptance, "evaluate", boom)
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path), io) == 1  # no criteria passed
    assert sorted(io.of("stop")) == sorted(UNITS)
    r = report(tmp_path)
    assert "bad numbers" in r["evaluate_error"] and (tmp_path / "out" / "samples.jsonl").stat().st_size > 0
    assert "scoring failed" in readme(tmp_path)


def test_a_failure_in_the_readme_still_leaves_one(tmp_path, monkeypatch):
    def boom(report):
        raise KeyError("x")

    monkeypatch.setattr(acceptance, "_readme", boom)
    io = FakeIO()
    acceptance.run(CFG, make_args(tmp_path), io)
    assert "could not be built" in readme(tmp_path) and report(tmp_path)["rc"] == 0


def test_import_and_real_io_need_no_linux_files(monkeypatch):
    monkeypatch.delattr(os, "sysconf", raising=False)
    importlib.reload(acceptance)  # no /proc, /sys or sysconf at import
    io = acceptance.RealIO("http://127.0.0.1:1")
    if os.name == "nt":  # no /proc here: the methods answer None, they do not raise
        assert io.proc(1) is None and io.cgroup("/x") is None and io.acceptance_runs() is None
    assert io.get_state() is None


# ------------------------------------------------------------------ round 3

def test_backstop_stays_armed_when_a_stop_is_not_confirmed(tmp_path, capsys):
    io = FakeIO(stop_fail={"iro-body"})
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    timer = f"{acceptance.BACKSTOP_PREFIX}{os.getpid()}.timer"
    assert ("stop", timer) not in io.calls
    b = report(tmp_path)["backstop"]
    assert b["armed"] and b["cancelled"] is False and "left ARMED" in b["note"]
    assert "left armed" in readme(tmp_path) and "left armed" in capsys.readouterr().err


def test_a_failing_print_cannot_abort_the_stops(tmp_path, monkeypatch):
    class Broken:
        def write(self, *a):
            raise OSError(5, "Input/output error")

        def flush(self):
            raise OSError(5, "Input/output error")

    io = FakeIO(stop_fail={"iro-body"})
    monkeypatch.setattr(sys, "stderr", Broken())
    monkeypatch.setattr(sys, "stdout", Broken())
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert "iro-perception" in io.of("stop") and io.active["iro-perception"] is False
    assert report(tmp_path)["rc"] == 3


def test_a_second_signal_during_the_stops_changes_nothing(tmp_path):
    io = FakeIO()
    sent = []

    def on_stop(unit):
        if not sent:
            sent.append(1)
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)

    io.on_stop = on_stop
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert sorted(io.of("stop")) == sorted(UNITS) and sent


def test_the_handler_ignores_every_signal_before_it_raises(tmp_path):
    io = FakeIO()
    real = io.get_state
    seen = {}

    def get_state():
        if io.polls == 3:
            signal.raise_signal(signal.SIGTERM)
        return real()

    io.get_state = get_state
    io.on_stop = lambda u: seen.setdefault("h", signal.getsignal(signal.SIGINT))
    acceptance.run(CFG, make_args(tmp_path), io)
    assert seen["h"] == signal.SIG_IGN


def test_a_signal_that_was_already_ignored_is_left_alone(tmp_path):
    old = signal.signal(signal.SIGTERM, signal.SIG_IGN)  # as under nohup (SIGHUP on a Pi)
    try:
        io = FakeIO()
        real = io.get_state
        inside = []

        def get_state():
            inside.append(signal.getsignal(signal.SIGTERM))
            return real()

        io.get_state = get_state
        acceptance.run(CFG, make_args(tmp_path), io)
        assert set(inside) == {signal.SIG_IGN} and signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, old)


def test_guard_time_is_on_the_same_clock_as_the_sensors(tmp_path):
    io = FakeIO(temp_fn=lambda t: 86.0 if t >= 10 else 60.0, state_none_until=3.0)
    assert acceptance.run(CFG, make_args(tmp_path), io) == 2
    hot = [json.loads(x) for x in (tmp_path / "out" / "sensors.jsonl").read_text().splitlines()
           if json.loads(x)["temp_c"] >= 85][0]
    g = report(tmp_path)["guard"]
    assert g["at_s"] == hot["t"] and "first /state answer" in report(tmp_path)["clock_zero"]
    assert "Times (t) count from the first /state answer" in readme(tmp_path)
    assert f"at t = {g['at_s']:.0f} s" in readme(tmp_path)


def test_a_refusal_stops_nothing_even_when_units_are_running(tmp_path):
    io = FakeIO(temp_fn=lambda t: 88.0, active={"iro-perception": True, "iro-body": True})
    io.leftovers = [f"{acceptance.BACKSTOP_PREFIX}1.timer"]
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.of("stop") == [] and io.of("start") == [] and io.runs == []
    assert not any(c[0] == "stop" for c in io.calls)  # not even a leftover timer
    assert io.active == {"iro-perception": True, "iro-body": True, "iro-agent": False}
    first = readme(tmp_path).splitlines()[2]
    assert first.startswith("Result: NOT PASSED (return code 3), refused to start: already at 88.0 C")


def test_not_measured_cases_say_so(tmp_path):
    io = FakeIO()
    io.throttled = None  # vcgencmd gave nothing
    acceptance.run(CFG, make_args(tmp_path), io)
    r = report(tmp_path)
    assert r["throttled_new_hex"] is None and r["before_start"]["throttled_hex"] is None
    assert "Throttle flags new during the run: not measured" in readme(tmp_path)


def test_a_failed_cgroup_read_is_skipped_not_a_restart(tmp_path):
    io = FakeIO()
    io.cgroup_fails = lambda t: 10 <= t < 12  # a flaky read mid-run
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    r = report(tmp_path)
    assert r["metrics"]["restarts"]["iro-body"] == 0
    assert r["metrics"]["units"]["iro-body"]["scope"] == "whole unit (cgroup)"
    rows = [json.loads(x) for x in (tmp_path / "out" / "sensors.jsonl").read_text().splitlines()]
    scopes = {p["scope"] for x in rows for p in x.get("procs", {}).values()}
    assert scopes == {"whole unit (cgroup)"}  # one source for the whole series


def test_leftover_backstops_are_stopped_before_the_new_one_is_armed(tmp_path):
    io = FakeIO()
    io.leftovers = [f"{acceptance.BACKSTOP_PREFIX}111.timer", f"{acceptance.BACKSTOP_PREFIX}222.timer"]
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    stop_left = [i for i, c in enumerate(io.log) if c[:2] == ("systemctl", "stop") and c[2].endswith("111.timer")]
    arm = [i for i, c in enumerate(io.log) if c[0] == "systemd-run"]
    assert stop_left and stop_left[0] < arm[0]
    left = report(tmp_path)["leftover_backstops"]
    assert [x["timer"] for x in left] == io.leftovers and all(x["cancelled"] for x in left)
    assert "111.timer" in readme(tmp_path)


def test_backstop_is_armed_before_the_first_start_in_one_call_log(tmp_path):
    io = FakeIO()
    acceptance.run(CFG, make_args(tmp_path), io)
    verbs = [(c[0], c[1] if c[0] == "systemctl" else None) for c in io.log]
    arm = verbs.index(("systemd-run", None))
    first_start = verbs.index(("systemctl", "start"))
    timer_stops = [i for i, c in enumerate(io.log) if c[:2] == ("systemctl", "stop") and c[2].endswith(".timer")]
    unit_stops = [i for i, c in enumerate(io.log) if c[:2] == ("systemctl", "stop") and not c[2].endswith(".timer")]
    assert arm < first_start and max(unit_stops) < max(timer_stops)


def test_laya_is_not_measured_without_iro_body(tmp_path):
    io = FakeIO()
    acceptance.run(CFG, make_args(tmp_path, units=["iro-perception"]), io)
    assert report(tmp_path)["laya_ready"].startswith("not measured")


def test_poll_rate_below_one_is_refused(tmp_path):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path, poll_hz=0.5), io) == 3 and io.calls == []


def test_the_report_says_what_frame_age_leaves_out(tmp_path):
    acceptance.run(CFG, make_args(tmp_path), FakeIO())
    assert "V4L2 buffer" in report(tmp_path)["frame_age_means"]
    assert "Frame age means: frame age is now_wall - frame_wall" in readme(tmp_path)
    assert "so the real age is larger" in readme(tmp_path)


# ------------------------------------------------------------------ one run at a time, and what earlier runs left

def test_is_acceptance_reads_the_command_line():
    yes = [
        ["/home/irorobo/pi_prithiveen/.venv/bin/python", "-m", "iro", "acceptance", "--units", "iro-perception"],
        ["python3", "-I", "-m", "iro", "--set", "a=b", "--config", "x.toml", "acceptance"],
        ["python3", "-m", "iro", "--set=a=b", "--backend", "pi", "acceptance", "--seconds", "5"],
        ["python3", "-m", "iro", "--se", "a=b", "acceptance"],  # argparse takes a prefix of --set
        ["python3", "-miro", "acceptance"],
        ["python3", "-m", "iro.__main__", "acceptance"],
    ]
    no = [
        ["bash", "-c", "cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --units iro-perception"],
        ["pgrep", "-af", "iro acceptance"],
        ["python3", "-m", "iro", "doctor"],
        ["python3", "-m", "iro", "say", "acceptance"],
        ["python3", "-m", "iro", "--set", "acceptance"],  # a value, not the command
        ["python3", "-m", "pytest", "tests/test_acceptance.py", "-k", "acceptance"],
        ["python3", "-m", "iro"],
        [],
    ]
    assert [a for a in yes if not acceptance.is_acceptance(a)] == []
    assert [a for a in no if acceptance.is_acceptance(a)] == []


def test_stop_targets_reads_a_backstops_units():
    exec_start = ("{ path=/usr/bin/systemctl ; argv[]=/usr/bin/systemctl --user stop iro-perception iro-body ; "
                  "ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; pid=0 ; code=(null) ; status=0/0 }")
    assert acceptance.stop_targets(exec_start) == ["iro-perception", "iro-body"]
    assert acceptance.stop_targets("iro acceptance backstop, pid 7: systemctl --user stop iro-body") == ["iro-body"]
    assert acceptance.stop_targets("systemctl --user stop") == []
    assert acceptance.stop_targets("") is None and acceptance.stop_targets(None) is None
    assert acceptance.stop_targets("/usr/bin/systemctl --user start iro-body") is None


def test_another_live_run_is_refused_and_nothing_is_touched(tmp_path):
    io = FakeIO(active={"iro-perception": True, "iro-body": True})
    io.others = {4242: "/home/irorobo/pi_prithiveen/.venv/bin/python -m iro acceptance --seconds 120"}
    io.leftovers = [f"{acceptance.BACKSTOP_PREFIX}4242.timer"]  # the live run's own backstop
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.runs == [] and not any(c[0] in ("start", "stop", "list-units") for c in io.calls)
    assert io.active == {"iro-perception": True, "iro-body": True, "iro-agent": False}
    r = report(tmp_path)
    assert r["stopped"] == "refused" and "another `iro acceptance` is running (pid 4242: " in r["error"]
    assert readme(tmp_path).splitlines()[2].endswith("nothing was started or stopped")


def test_it_refuses_when_it_cannot_tell_whether_another_run_is_alive(tmp_path):
    io = FakeIO()
    io.others = None
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert io.runs == [] and io.of("start") == [] and io.of("stop") == []
    assert "cannot tell whether another `iro acceptance` is running" in report(tmp_path)["error"]


def test_a_dead_runs_backstop_is_done_now_then_cancelled(tmp_path):
    # the earlier run was killed: its units still run, and its timer would fire in the middle of this run
    io = FakeIO(active={"iro-perception": True, "iro-body": True})
    timer = f"{acceptance.BACKSTOP_PREFIX}777.timer"
    io.leftovers = [timer]
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    arm = next(i for i, c in enumerate(io.log) if c[0] == "systemd-run")
    early = [c[1:] for c in io.log[:arm]]
    assert {("stop", "iro-body"), ("stop", "iro-perception"), ("stop", timer)} <= set(early)
    assert early.index(("stop", "iro-perception")) < early.index(("stop", timer))  # the units first, then the timer
    assert io.of("start") == UNITS  # this run then starts them itself, and stops them at the end
    assert not io.active["iro-perception"] and not io.active["iro-body"]
    r = report(tmp_path)
    (left,) = r["leftover_backstops"]
    assert left["timer"] == timer and left["units"] == ["iro-perception", "iro-body", "iro-agent"]
    assert left["cancelled"] and all(s["confirmed"] for s in left["stops"].values())
    assert r["units_before_leftovers"]["iro-body"] == "active" and r["units_before"]["iro-body"] == "inactive"
    assert r["started"] == UNITS and r["backstop"]["units"] == ["iro-perception", "iro-body", "iro-agent"]
    text = readme(tmp_path)
    assert "777.timer (waiting): its run had ended" in text and "iro-body (confirmed)" in text
    assert "Units before an earlier run's leftovers were stopped: iro-perception active" in text


def test_a_dead_runs_unit_that_wont_stop_keeps_its_backstop_and_nothing_starts(tmp_path, capsys):
    io = FakeIO(active={"iro-body": True}, stop_fail={"iro-body"})
    timer = f"{acceptance.BACKSTOP_PREFIX}777.timer"
    io.leftovers = [timer]
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert ("stop", timer) not in io.calls and io.runs == [] and io.of("start") == []
    r = report(tmp_path)
    assert r["stopped"] == "refused" and r["leftover_backstops"][0]["cancelled"] is False and r["stops"] == {}
    err = capsys.readouterr().err
    assert "iro-body, left by an earlier run, could not be confirmed stopped" in err and "stays armed" in err
    text = readme(tmp_path)
    assert text.splitlines()[4].startswith("- iro-body, left by an earlier run")  # the WARNING block comes first
    assert "refused to start" in text and "an earlier run's leftover backstop was dealt with" in text


def test_a_backstop_whose_units_cannot_be_read_is_left_armed(tmp_path):
    io = FakeIO()
    timer = f"{acceptance.BACKSTOP_PREFIX}777.timer"
    io.leftovers, io.leftover_cmds = [timer], {timer: None}
    assert acceptance.run(CFG, make_args(tmp_path), io) == 3
    assert ("stop", timer) not in io.calls and io.runs == [] and io.of("stop") == [] and io.of("start") == []
    assert "could not be read" in report(tmp_path)["leftover_backstops"][0]["note"]


def test_a_backstop_that_fired_already_is_only_cleared(tmp_path):
    # it stopped its units at its time; iro-body was started again by hand since, and isn't this run's to stop
    io = FakeIO(active={"iro-body": True})
    timer = f"{acceptance.BACKSTOP_PREFIX}777.timer"
    io.leftovers, io.leftover_state = [timer], {timer: "elapsed"}
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert ("stop", timer) in io.calls and io.active["iro-body"] is True
    assert io.of("start") == ["iro-perception"] and io.of("stop") == ["iro-perception"]
    r = report(tmp_path)
    left = r["leftover_backstops"][0]
    assert left["units"] is None and left["stops"] == {} and "fired already" in left["note"]
    assert r["units_before_leftovers"] is None


def test_the_backstop_names_its_units_in_its_description(tmp_path):
    io = FakeIO(active={"iro-body": True})
    acceptance.run(CFG, make_args(tmp_path), io)
    (args,) = io.runs
    desc = next(a for a in args if a.startswith("--description="))
    assert acceptance.stop_targets(desc) == ["iro-perception", "iro-agent"] == list(args[args.index("stop") + 1:])


# ---- RealIO on a fake /sys and /proc tree

def fake_tree(tmp_path):
    root = tmp_path / "root"
    files = {
        "sys/class/thermal/thermal_zone0/temp": "61250\n",
        "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq": "2400000\n",
        "proc/42/status": "Name:\ta) b\nVmHWM:\t  2048 kB\nVmRSS:\t1024 kB\n",
        "proc/42/stat": "42 (a) b) S 1 2 3 4 5 6 7 8 9 10 700 300 0 0 20 0 1\n",
        "proc/43/status": "Name:\tw\nVmHWM:\t 900 kB\nVmRSS:\t512 kB\n",
        "sys/fs/cgroup/app.slice/x.service/cpu.stat": "usage_usec 2500000\nuser_usec 1\n",
        "sys/fs/cgroup/app.slice/x.service/memory.peak": "104857600\n",
        "sys/fs/cgroup/app.slice/x.service/cgroup.procs": "42\n43\n99\n",  # 99 exited
    }
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return root


def test_real_io_reads_a_fake_tree(tmp_path, monkeypatch):
    root = fake_tree(tmp_path)
    io = acceptance.RealIO("http://127.0.0.1:1", root=str(root), clk_tck=100)
    monkeypatch.setattr(acceptance.RealIO, "_vcgencmd", staticmethod(
        lambda *a: "throttled=0x50000\n" if a[0] == "get_throttled" else "EXT5V_V volt(24)=5.07600000V\n"))
    assert io.read_sensors() == {"temp_c": 61.25, "clock_khz": 2400000.0, "throttled": 0x50000}
    assert io.ext5v() == pytest.approx(5.076)
    assert io.proc(42) == {"hwm_kb": 2048, "rss_kb": 1024, "cpu_s": 10.0}
    assert io.proc(7) is None
    assert io.cgroup("/app.slice/x.service") == {"cpu_s": 2.5, "peak_kb": 102400, "rss_kb": 1536}
    assert io.cgroup("/nothing") is None


def test_real_io_cgroup_without_memory_peak_and_without_vcgencmd(tmp_path, monkeypatch):
    root = fake_tree(tmp_path)
    (root / "sys/fs/cgroup/app.slice/x.service/memory.peak").unlink()
    io = acceptance.RealIO("http://127.0.0.1:1", root=str(root), clk_tck=100)
    assert io.cgroup("/app.slice/x.service")["peak_kb"] is None
    monkeypatch.setattr(acceptance.RealIO, "_vcgencmd", staticmethod(lambda *a: None))
    assert io.ext5v() is None and io.read_sensors()["throttled"] is None


def test_real_io_finds_other_acceptance_runs_in_proc(tmp_path):
    root, me = tmp_path / "root", os.getpid()
    argv = lambda *words: "".join(w + "\x00" for w in words).encode()  # /proc/<pid>/cmdline: NUL after each word
    py = "/home/irorobo/pi_prithiveen/.venv/bin/python"
    run = argv(py, "-m", "iro", "acceptance", "--seconds", "120")
    cmdlines = {
        me + 1: run,
        me + 2: argv("bash", "-c", "cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --seconds 120"),  # a shell
        me + 3: argv(py, "-m", "iro", "body", "--no-agent"),
        me + 4: b"",  # a zombie
        me: run,  # this process
    }
    for pid, raw in cmdlines.items():
        (root / f"proc/{pid}").mkdir(parents=True)
        (root / f"proc/{pid}/cmdline").write_bytes(raw)
    (root / f"proc/{me + 5}").mkdir()  # it ended meanwhile: no cmdline left
    (root / "proc/self").mkdir()
    io = acceptance.RealIO("http://127.0.0.1:1", root=str(root))
    assert io.acceptance_runs() == {me + 1: f"{py} -m iro acceptance --seconds 120"}
    assert acceptance.RealIO("http://127.0.0.1:1", root=str(tmp_path / "nothing")).acceptance_runs() is None
