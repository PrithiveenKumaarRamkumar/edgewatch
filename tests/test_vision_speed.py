"""Speed and memory: the timing loop on a fake clock, and the worker in a real fresh process."""
from __future__ import annotations

import numpy as np
import pytest

from edgewatch.bench import vision_speed
from edgewatch.bench.vision_speed import count_params, detector_ecfg, measure, peak_rss_mb, rss_mb, time_calls


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def step(self, dt):
        def fn():
            self.t += dt
        return fn


def test_time_calls_stops_after_both_minimums():
    c = FakeClock()
    r = time_calls(c.step(0.01), warmup=0, min_runs=200, min_seconds=1, clock=c)
    assert r["n"] == 200
    c = FakeClock()
    r = time_calls(c.step(0.01), warmup=0, min_runs=200, min_seconds=5, clock=c)
    assert r["n"] == 500
    assert r["p50_ms"] == pytest.approx(10.0) and r["mean_ms"] == pytest.approx(10.0)


def test_time_calls_gives_up_on_a_slow_model():
    c = FakeClock()
    r = time_calls(c.step(2.0), warmup=0, min_runs=200, min_seconds=5, max_seconds=10, clock=c)
    assert r["n"] == 5


def test_time_calls_excludes_warmup():
    c = FakeClock()
    calls = []

    def fn():
        calls.append(1)
        c.t += 0.1 if len(calls) <= 3 else 0.01

    r = time_calls(fn, warmup=3, min_runs=10, min_seconds=0, clock=c)
    assert r["n"] == 10 and r["p95_ms"] == pytest.approx(10.0)


@pytest.fixture
def stand_in(tmp_path):
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T = onnx.helper, onnx.TensorProto
    w = onnx.numpy_helper.from_array(np.ones((64, 4), np.float32), "w")
    graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])], "g",
                         [h.make_tensor_value_info("x", T.FLOAT, ["n", 64])],
                         [h.make_tensor_value_info("y", T.FLOAT, ["n", 4])], initializer=[w])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 10
    p = tmp_path / "tiny.onnx"
    onnx.save(model, str(p))
    return p


def test_count_params(stand_in, tmp_path):
    assert count_params(stand_in) == 256
    other = tmp_path / "x.tflite"
    other.write_bytes(b"x")
    assert count_params(other) is None


def test_worker_times_a_stand_in_onnx_in_a_fresh_process(stand_in):
    r = measure({"what": "onnx", "key": "tiny", "path": str(stand_in), "threads": 1,
                 "timing": {"warmup": 1, "min_runs": 5, "min_seconds": 0.3, "max_seconds": 5}}, timeout_s=120)
    assert not r.get("error")
    assert r["load_s"] > 0 and r["rss_load_mb"] > 0 and r["latency"]["n"] >= 5
    assert r["infer_latency"]["n"] >= 5 and r["rss_peak_mb"] >= r["rss_import_mb"]
    loop = r["loop"]                                    # what else the machine did around the timed loop
    assert set(loop) == {"seconds", "on_ac", "system_cpu_pct", "own_cpu_pct", "other_cpu_pct", "cpu_mhz", "arm_mhz",
                         "temp_c", "throttled_before", "throttled"}
    assert loop["seconds"] >= 0.3 and 0 <= loop["own_cpu_pct"] <= 100 and 0 <= loop["system_cpu_pct"] <= 100


def _ns(**kw):
    from types import SimpleNamespace

    return SimpleNamespace(**kw)


def test_loop_conditions_split_system_and_own_cpu_and_read_power_and_frequency(monkeypatch):
    import psutil

    from edgewatch.bench import sysmon

    times = iter([_ns(user=10.0, system=5.0, idle=85.0), _ns(user=40.0, system=15.0, idle=145.0)])   # 100 s of CPU time
    own = iter([_ns(user=1.0, system=0.0), _ns(user=21.0, system=4.0)])                               # 24 s of it ours
    batteries = iter([_ns(power_plugged=True, percent=90), _ns(power_plugged=False, percent=89)])   # unplugged mid-loop
    freqs = iter([_ns(current=1498.0, max=1498.0), _ns(current=998.0, max=1498.0)])
    clock = iter([0.0, 12.5])
    monkeypatch.setattr(psutil, "cpu_times", lambda percpu=False: next(times))
    monkeypatch.setattr(psutil, "sensors_battery", lambda: next(batteries))
    monkeypatch.setattr(psutil, "cpu_freq", lambda percpu=False: next(freqs))
    monkeypatch.setattr(sysmon, "cpu_temp_c", lambda: 61.2)
    flags = iter(["0x0", "0x50000"])                     # under-voltage came and went during the loop
    monkeypatch.setattr(sysmon, "throttled", lambda: next(flags))
    arm = iter([2400.0, 1500.0])                                        # the Pi's real clock, before and after
    monkeypatch.setattr(sysmon, "arm_mhz", lambda: next(arm))
    with sysmon.LoopConditions(proc=_ns(cpu_times=lambda: next(own)), clock=lambda: next(clock)) as lc:
        pass
    assert lc.result == {"seconds": 12.5, "on_ac": False, "system_cpu_pct": 40.0, "own_cpu_pct": 24.0,
                         "other_cpu_pct": 16.0, "cpu_mhz": [1498, 998], "arm_mhz": [2400, 1500], "temp_c": 61.2,
                         "throttled_before": "0x0", "throttled": "0x50000"}


def test_loop_conditions_without_sensors(monkeypatch):
    import psutil

    from edgewatch.bench import sysmon

    def no_freq(percpu=False):
        raise NotImplementedError("no cpu_freq here")

    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(psutil, "cpu_freq", no_freq)
    monkeypatch.setattr(sysmon, "cpu_temp_c", lambda: None)
    monkeypatch.setattr(sysmon, "throttled", lambda: None)
    monkeypatch.setattr(sysmon, "arm_mhz", lambda: None)
    with sysmon.LoopConditions() as lc:
        pass
    r = lc.result
    assert (r["on_ac"], r["cpu_mhz"], r["arm_mhz"], r["temp_c"], r["throttled_before"], r["throttled"]) == \
        (None, None, None, None, None, None)


def test_arm_clock_is_read_from_vcgencmd(monkeypatch):
    from edgewatch.bench import sysmon

    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return _ns(stdout="frequency(0)=2400023808\n")

    monkeypatch.setattr(sysmon.shutil, "which", lambda name: "/usr/bin/vcgencmd")
    monkeypatch.setattr(sysmon.subprocess, "run", run)
    assert sysmon.arm_mhz() == pytest.approx(2400.023808)
    assert calls == [["vcgencmd", "measure_clock", "arm"]]


def test_arm_clock_off_the_pi_or_unreadable_is_none(monkeypatch):
    from edgewatch.bench import sysmon

    monkeypatch.setattr(sysmon.shutil, "which", lambda name: None)
    assert sysmon.arm_mhz() is None
    monkeypatch.setattr(sysmon.shutil, "which", lambda name: "/usr/bin/vcgencmd")
    monkeypatch.setattr(sysmon.subprocess, "run", lambda cmd, **kw: _ns(stdout="error=1 error_msg=\"bad\"\n"))
    assert sysmon.arm_mhz() is None


@pytest.mark.parametrize("what,key", [("detector", "ultraface"), ("person", "yolov8n_640")])
def test_worker_times_detectors_and_person_models_on_the_given_frame(monkeypatch, tmp_path, what, key, cv2_threads):
    from edgewatch.bench import vision_worker
    from edgewatch.emotion import faces
    from edgewatch.perception import ort_detector

    seen = []

    class Recorder:
        def __init__(self, *a, **kw):
            pass

        def detect(self, img):
            seen.append(img)
            return type("R", (), {"infer_ms": 1.0})()

    monkeypatch.setattr(faces, "make_detector", lambda ecfg, models_dir: Recorder())
    monkeypatch.setattr(ort_detector, "OrtDetector", Recorder)
    frame = np.arange(37 * 53 * 3, dtype=np.uint8).reshape(37, 53, 3)   # not the 480x640 noise fallback
    np.save(tmp_path / "frame.npy", frame)
    r = vision_worker._run({"what": what, "key": key, "threads": 1, "models_dir": str(tmp_path), "yolo_dir": str(tmp_path),
                            "input_npy": str(tmp_path / "frame.npy"),
                            "timing": {"warmup": 1, "min_runs": 3, "min_seconds": 0, "max_seconds": 5}})
    assert r["error"] is None and len(seen) >= 4
    assert all(img.shape == (37, 53, 3) and np.array_equal(img, frame) for img in seen)
    assert cv2_threads == [1]                     # OpenCV's resizes run on the row's thread count too


@pytest.fixture
def cv2_threads(monkeypatch):
    """The cv2.setNumThreads calls an in-process worker run makes (kept away from this test process's OpenCV)."""
    import cv2

    calls = []
    monkeypatch.setattr(cv2, "setNumThreads", lambda n: calls.append(n))
    return calls


def test_worker_sets_opencvs_threads_for_every_job_that_names_them(monkeypatch, stand_in, cv2_threads):
    from edgewatch.bench import vision_worker
    from edgewatch.emotion import faces, onnx_classifier

    class Fake:
        def predict(self, crops):
            return np.ones((len(crops), 7)) / 7

        def detect(self, img):
            return []

    monkeypatch.setattr(onnx_classifier, "classifier_for", lambda key, d, threads=1: Fake())
    monkeypatch.setattr(faces, "make_detector", lambda ecfg, d: Fake())
    vision_worker._run({"what": "classifier", "key": "deepface", "threads": 2, "timing": TINY_TIMING})
    vision_worker._run({"what": "onnx", "key": "tiny", "path": str(stand_in), "threads": 4, "timing": TINY_TIMING})
    vision_worker._run({"what": "detector", "key": "mediapipe", "threads": None, "timing": TINY_TIMING})  # not settable
    assert cv2_threads == [2, 4]


TINY_TIMING = {"warmup": 1, "min_runs": 5, "min_seconds": 0, "max_seconds": 5}


def test_worker_starts_no_sampler_and_no_thread_beside_the_timed_loop(monkeypatch, stand_in, cv2_threads):
    import threading

    from edgewatch.bench import sysmon, vision_worker

    made, during = [], []
    real_sampler, real_time_calls = sysmon.Sampler, vision_speed.time_calls

    class Spy(real_sampler):
        def __init__(self, *a, **kw):
            made.append(kw)
            super().__init__(*a, **kw)

    def timed(fn, **kw):
        during.append(threading.active_count())
        return real_time_calls(fn, **kw)

    monkeypatch.setattr(sysmon, "Sampler", Spy)
    monkeypatch.setattr(vision_speed, "time_calls", timed)
    before = threading.active_count()
    r = vision_worker._run({"what": "onnx", "key": "tiny", "path": str(stand_in), "threads": 1, "timing": TINY_TIMING})
    assert made == [] and during == [before]                   # nothing samples beside the timed loop
    peak = peak_rss_mb()
    assert r["rss_peak_mb"] >= r["rss_load_mb"] and (peak is None or r["rss_peak_mb"] <= peak)  # the OS's lifetime peak


def test_worker_reports_an_error_for_a_missing_file(tmp_path):
    r = measure({"what": "onnx", "key": "x", "path": str(tmp_path / "none.onnx"), "threads": 1}, timeout_s=120)
    assert r["error"]


def test_worker_prints_the_traceback_of_a_failure_to_stderr(capsys):
    import json

    from edgewatch.bench import vision_worker

    assert vision_worker.main([json.dumps({"what": "nonsense"})]) == 1
    out, err = capsys.readouterr()
    assert json.loads(out.strip().splitlines()[-1]) == {"error": "ValueError: unknown job kind 'nonsense'"}
    assert "Traceback (most recent call last)" in err and "unknown job kind" in err


def test_measure_survives_child_output_that_is_not_text(monkeypatch):
    import subprocess
    import sys

    real_run = subprocess.run
    script = ("import sys; sys.stdout.buffer.write(b'\\x81\\xff not json\\n'); "
              "sys.stderr.buffer.write(b'worker died \\x81\\xff'); sys.exit(1)")

    def child(cmd, **kw):                            # the worker's command, swapped for one that writes stray bytes
        return real_run([sys.executable, "-c", script], **kw)

    monkeypatch.setattr(vision_speed.subprocess, "run", child)
    r = measure({"what": "onnx"}, timeout_s=60)
    assert r["error"].startswith("worker died")


def test_detector_ecfg():
    assert detector_ecfg("yunet_int8", 320, 2) == {
        "detector": "yunet", "yunet_model": "face_detection_yunet_2023mar_int8.onnx",
        "detect_max_side": 320, "detector_threads": 2}
    e = detector_ecfg("ultraface", None, 4)
    assert e["detector"] == "ultraface" and "yunet_model" not in e and e["detector_threads"] == 4


def test_peak_rss_is_at_least_current_rss():
    peak = peak_rss_mb()
    if peak is None:
        pytest.skip("no OS peak figure here")
    assert peak >= rss_mb() * 0.99


def test_vmhwm_is_read_in_megabytes():
    status = "Name:\tpython3\nVmPeak:\t  900000 kB\nVmHWM:\t    2048 kB\nVmRSS:\t    1024 kB\n"
    assert vision_speed.vmhwm_mb(status) == pytest.approx(2.097152)
    assert vision_speed.vmhwm_mb("Name:\tpython3\n") is None


def test_peak_rss_on_linux_is_vmhwm_not_ru_maxrss(tmp_path):
    """On Linux, exec carries the parent's ru_maxrss into the child, so a fresh worker would look at least as large
    as the benchmark's own process. VmHWM starts fresh at exec."""
    status = tmp_path / "status"
    status.write_text("Name:\tpython3\nVmHWM:\t  163840 kB\n")
    assert peak_rss_mb(platform="linux", status_path=status) == pytest.approx(167.77216)


def test_peak_rss_on_linux_without_vmhwm_is_none(tmp_path):
    assert peak_rss_mb(platform="linux", status_path=tmp_path / "missing") is None
