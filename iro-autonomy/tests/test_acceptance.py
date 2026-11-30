"""iro acceptance: scoring, the temperature guard, and that no exit path leaves a started unit running."""
import json
from types import SimpleNamespace

import pytest

from iro import acceptance

UNITS = ["iro-perception", "iro-body"]


def state_at(t, fps=15.0, age=0.08, person_age=0.6, dropped=0, frames0=0, camera_fps=15):
    return {"now_wall": 1000.0 + t, "frame_wall": 1000.0 + t - age, "frames": frames0 + int(round(fps * t)),
            "dropped": dropped, "capped": 0, "fps": fps,
            "person": {"age_s": min(person_age, 0.1 + t), "calls": int(t), "error": None, "skipped": 0},
            "settings": {"camera_fps": camera_fps}}


def samples(fps=15.0, age=0.08, person_age=0.6, dropped_at_end=0, seconds=120, **kw):
    out = []
    for i in range(seconds * 2 + 1):
        t = i / 2
        s = state_at(t, fps=fps, age=age, person_age=person_age, **kw)
        s["dropped"] = dropped_at_end if i == seconds * 2 else 0
        out.append(s)
    return out


class FakeIO:
    def __init__(self, state_fn=None, temp_fn=lambda t: 55.0, fail_on_poll=None, state_none_from=None):
        self.t = 0.0
        self.calls = []
        self.state_fn = state_fn or (lambda t: state_at(t))
        self.temp_fn = temp_fn
        self.polls = 0
        self.fail_on_poll = fail_on_poll
        self.state_none_from = state_none_from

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
        return self.state_fn(self.t)

    def read_sensors(self):
        return {"temp_c": self.temp_fn(self.t), "clock_khz": 2400000.0, "throttled": 0x50000}

    def systemctl(self, *args):
        self.calls.append(args)
        if args[:3] == ("show", "-p", "MainPID"):
            return 0, str(100 + UNITS.index(args[-1]))
        return 0, ""

    def proc(self, pid):
        return {"hwm_kb": 200 * 1024, "rss_kb": 150 * 1024, "cpu_s": self.t * 0.5}

    def of(self, verb):
        return [c[1] for c in self.calls if c[0] == verb]


def make_args(tmp_path, **kw):
    d = dict(seconds=20.0, warmup=5.0, max_temp=85.0, poll_hz=2.0, units=list(UNITS), no_start=False,
             out=str(tmp_path / "out"))
    d.update(kw)
    return SimpleNamespace(**d)


CFG = {"perception": {"url": "http://127.0.0.1:8765"}}


def report(tmp_path):
    return json.loads((tmp_path / "out" / "report.json").read_text())


def test_evaluate_pass():
    r = acceptance.evaluate(samples(), [], 15.0)
    m = r["metrics"]
    assert m["fps"] == pytest.approx(15.0, abs=0.1)
    assert m["frame_age_p95"] == pytest.approx(0.08, abs=1e-6)
    assert m["person_age_max"] == 0.6
    assert m["dropped"] == 0
    assert all(r["criteria"].values()) and r["passed"]


@pytest.mark.parametrize("kw,failing", [
    ({"fps": 12.0}, "fps"),
    ({"age": 0.25}, "frame_age_p95"),
    ({"person_age": 1.4}, "person_age"),
    ({"dropped_at_end": 3}, "dropped"),
])
def test_evaluate_fails_each_criterion(kw, failing):
    r = acceptance.evaluate(samples(**kw), [], 15.0)
    assert not r["passed"]
    assert [k for k, ok in r["criteria"].items() if not ok] == [failing]


def test_evaluate_no_samples_fails():
    assert not acceptance.evaluate([], [], 15.0)["passed"]


def test_evaluate_units_and_sensors():
    sensors = [{"t": t, "temp_c": 60.0 + t, "clock_khz": 2400000.0 - t * 1000, "throttled": 0x1 if t == 1 else 0x50000,
                "procs": {"iro-body": {"hwm_kb": 1024 * (100 + t), "rss_kb": 1, "cpu_s": 0.25 * t}}}
               for t in range(0, 11)]
    m = acceptance.evaluate(samples(), sensors, 15.0)["metrics"]
    assert m["temp_max_c"] == 70.0 and m["throttled_union"] == "0x50001"
    assert m["units"]["iro-body"]["peak_mb"] == 110.0
    assert m["units"]["iro-body"]["cpu_share"] == pytest.approx(0.25)


def test_run_pass(tmp_path):
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path), io) == 0
    assert io.of("start") == UNITS
    assert sorted(io.of("stop")) == sorted(UNITS)
    out = tmp_path / "out"
    for name in ("report.json", "README.md", "samples.jsonl", "sensors.jsonl"):
        assert (out / name).exists()
    assert report(tmp_path)["passed"] is True
    assert (out / "README.md").read_text().startswith("# IRO acceptance run")


def test_run_fail_returns_1(tmp_path):
    io = FakeIO(state_fn=lambda t: state_at(t, fps=10.0))
    assert acceptance.run(CFG, make_args(tmp_path), io) == 1
    assert sorted(io.of("stop")) == sorted(UNITS)


def test_guard_stops_units(tmp_path):
    io = FakeIO(temp_fn=lambda t: 85.0 if t >= 30 else 60.0)
    rc = acceptance.run(CFG, make_args(tmp_path, seconds=120.0, warmup=20.0), io)
    assert rc == 2
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert io.t < 40  # ended early
    assert report(tmp_path)["stopped"] == "temperature"


def test_units_stopped_on_error(tmp_path):
    io = FakeIO(fail_on_poll=5)
    rc = acceptance.run(CFG, make_args(tmp_path), io)
    assert rc != 0
    assert sorted(io.of("stop")) == sorted(UNITS)
    assert report(tmp_path)["stopped"] == "error"


def test_units_stopped_on_keyboard_interrupt(tmp_path):
    io = FakeIO(fail_on_poll=5)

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
    assert report(tmp_path)["stopped"] == "state-lost"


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
    io = FakeIO()
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 0
    assert io.of("start") == [] and io.of("stop") == []


def test_no_start_error_leaves_units(tmp_path):
    io = FakeIO(fail_on_poll=3)
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 3
    assert io.of("stop") == []


def test_no_start_guard_still_stops(tmp_path):
    io = FakeIO(temp_fn=lambda t: 90.0)
    assert acceptance.run(CFG, make_args(tmp_path, no_start=True), io) == 2
    assert sorted(io.of("stop")) == sorted(UNITS)


def test_warmup_not_scored(tmp_path):
    # 40 frames are dropped in the warm-up only; the scored part is clean
    def state(t):
        s = state_at(t)
        s["dropped"] = 40 if t >= 2 else 0
        return s

    io = FakeIO(state_fn=state)
    assert acceptance.run(CFG, make_args(tmp_path, seconds=20.0, warmup=10.0), io) == 0
    r = report(tmp_path)
    assert r["metrics"]["dropped"] == 0
    rows = [json.loads(x) for x in (tmp_path / "out" / "samples.jsonl").read_text().splitlines()]
    assert any(x["warmup"] for x in rows) and any(not x["warmup"] for x in rows)


def test_import_touches_no_linux_files():
    import importlib

    importlib.reload(acceptance)  # must not raise on Windows
