import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from edgewatch.emotion.person import PersonCheck
from edgewatch.perception.base import Detection, DetectResult

ROOT = Path(__file__).resolve().parents[1]
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12902400\n"


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met in time")


def frame(i, w=640, h=480):
    return np.full((h, w, 3), i % 256, np.uint8)


class FakePersonDetector:
    """Stands in for OrtDetector: records each frame's marker value; optional delay, a gate (a threading.Event) that
    blocks the call until the test sets it, and failure on given call numbers."""

    def __init__(self, *args, delay=0.0, gate=None, fail_on=(), **kwargs):
        self.seen, self.delay, self.gate, self.fail_on = [], delay, gate, set(fail_on)

    def detect(self, img):
        self.seen.append(int(img[0, 0, 0]))
        if self.gate is not None:
            self.gate.wait()
        if self.delay:
            time.sleep(self.delay)
        if len(self.seen) in self.fail_on:
            raise RuntimeError("boom")
        return DetectResult([Detection("person", 0.9, tuple(np.float32(v) for v in (64.0, 48.0, 320.0, 432.0)), 0)])


def test_checks_run_on_frame_time_twice_a_second():
    det = FakePersonDetector()
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    try:
        for i in range(30):                                   # 2 s of a 15 fps camera
            calls = pc.calls
            pc.submit(frame(i), i / 15)
            if i in (0, 8, 16, 24):
                wait_for(lambda: pc.calls == calls + 1)
        assert det.seen == [0, 8, 16, 24]
    finally:
        pc.close()


def test_a_busy_check_never_blocks_the_loop_and_the_newest_due_frame_wins():
    det = FakePersonDetector(delay=0.3)
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    try:
        pc.submit(frame(0), 0.0)
        wait_for(lambda: det.seen == [0])                     # the first call is running
        t0 = time.perf_counter()
        pc.submit(frame(1), 0.5)
        pc.submit(frame(2), 1.0)
        assert time.perf_counter() - t0 < 0.05
        wait_for(lambda: pc.calls == 2)
        assert det.seen == [0, 2] and pc.state(1.0)["skipped"] == 1
    finally:
        pc.close()


def test_boxes_are_fractions_of_the_frame_that_was_checked():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector())
    try:
        pc.submit(frame(0, 640, 480), 0.0)
        wait_for(lambda: pc.calls == 1)
        st = pc.state(0.2)
        assert st["count"] == 1 and st["persons"] == [{"box": [0.1, 0.1, 0.4, 0.8], "score": 0.9}]
        assert (st["t"], st["age_s"], st["error"]) == (0.0, 0.2, None)
        assert all(type(v) is float for v in st["persons"][0]["box"] + [st["persons"][0]["score"]])
        pc.submit(frame(1, 1280, 720), 0.5)
        wait_for(lambda: pc.calls == 2)
        assert pc.state(0.5)["persons"][0]["box"] == [0.05, 0.067, 0.2, 0.533]
    finally:
        pc.close()


def test_a_failing_call_clears_the_result_and_the_next_due_frame_recovers():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector(fail_on={2}))
    try:
        for i, t in enumerate((0.0, 0.5, 1.0)):
            pc.submit(frame(i), t)
            wait_for(lambda: pc.calls == i + 1)
            st = pc.state(t)
            if i == 1:
                assert st["count"] is None and st["persons"] == [] and "boom" in st["error"]
        assert st["count"] == 1 and st["error"] is None
    finally:
        pc.close()


def test_a_frame_without_a_shape_is_a_failed_call_and_the_next_due_frame_recovers():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector())
    try:
        pc.submit(None, 0.0)                                  # no .shape: that call fails, the worker carries on
        wait_for(lambda: pc.calls == 1)
        assert "AttributeError" in pc.state(0.0)["error"]
        pc.submit(frame(1), 0.5)
        wait_for(lambda: pc.calls == 2)
        st = pc.state(0.5)
        assert st["count"] == 1 and st["error"] is None
    finally:
        pc.close()


class UnreadableResult(FakePersonDetector):
    """detect() returns what the check can't read: an object without `.detections`, or a second box that breaks the
    box loop partway through."""

    def __init__(self, broken):
        super().__init__()
        self.broken = broken

    def detect(self, img):
        self.seen.append(int(img[0, 0, 0]))
        if self.broken == "detections":
            return object()
        return DetectResult([Detection("person", 0.9, (64.0, 48.0, 320.0, 432.0), 0), Detection("person", 0.8, None, 0)])


@pytest.mark.parametrize("broken,error", [("detections", "AttributeError"), ("box", "TypeError")])
def test_an_unreadable_result_turns_the_check_off_and_leaves_no_half_built_result(broken, error):
    det = UnreadableResult(broken)
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    try:
        pc.submit(frame(0), 0.0)
        wait_for(lambda: pc.state(0.0)["error"])
        st = pc.state(0.0)
        assert error in st["error"] and st["count"] is None and st["persons"] == []
        calls = pc.calls
        t0 = time.perf_counter()
        for i in range(1, 5):
            pc.submit(frame(i), i * 0.5)
        assert time.perf_counter() - t0 < 0.05                # submit still returns at once
        time.sleep(0.3)                                       # time for a further call, if one were made
        assert pc.calls == calls and det.seen == [0] and pc.state(2.0)["error"] == st["error"]
    finally:
        pc.close()


def test_a_model_that_wont_load_turns_the_check_off(tmp_path):
    pointer = tmp_path / "yolov8n_320.onnx"
    pointer.write_text(LFS_POINTER)
    pc = PersonCheck({"every_s": 0.5}, pointer)
    try:
        wait_for(lambda: pc.state(0.0)["error"])
        assert pc.state(0.0)["error"].startswith("model failed to load")
        pc.submit(frame(0), 0.0)
        assert pc.calls == 0
    finally:
        pc.close()
    missing = PersonCheck({"every_s": 0.5}, tmp_path / "absent.onnx")
    try:
        wait_for(lambda: missing.state(0.0)["error"])
        assert missing.state(0.0)["error"] == f"model not found: {tmp_path / 'absent.onnx'}"
    finally:
        missing.close()


def test_before_its_first_result_the_check_reports_nothing_yet():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector())
    try:
        st = pc.state(3.0)
        assert {k: st[k] for k in ("t", "age_s", "count", "persons", "ms_p50", "calls", "skipped", "error")} == \
            {"t": None, "age_s": None, "count": None, "persons": [], "ms_p50": None, "calls": 0, "skipped": 0, "error": None}
    finally:
        pc.close()


def test_close_returns_while_a_call_is_blocked_and_the_pending_frame_never_runs():
    gate = threading.Event()
    det = FakePersonDetector(gate=gate)
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    pc.submit(frame(0), 0.0)
    wait_for(lambda: det.seen == [0])                     # the call is running, blocked on the gate
    pc.submit(frame(1), 0.5)                              # a due frame waits behind it
    t0 = time.perf_counter()
    pc.close()
    assert time.perf_counter() - t0 < 2.5                 # a bounded join, not a wait for the call
    assert not gate.is_set() and pc.thread.is_alive()
    gate.set()
    pc.thread.join(timeout=3)
    assert not pc.thread.is_alive() and det.seen == [0]   # it saw the stop and skipped the pending frame


MODEL = ROOT / "models" / "yolo" / "yolov8n_320.onnx"


@pytest.mark.skipif(not MODEL.is_file() or MODEL.stat().st_size < 1_000_000, reason="yolov8n_320.onnx not pulled (git lfs pull)")
def test_the_real_person_model_runs_in_its_thread():
    cap = cv2.VideoCapture(str(ROOT / "handoff" / "assets" / "faces_test.mp4"))
    ok, img = cap.read()
    cap.release()
    assert ok
    pc = PersonCheck({"every_s": 0.5, "threads": 1}, MODEL)
    try:
        pc.submit(img, 0.0)
        wait_for(lambda: pc.calls == 1, timeout=20)
        st = pc.state(0.0)
        assert st["error"] is None and isinstance(st["count"], int) and st["ms_p50"] > 0
        json.dumps(st)
        assert all(type(v) is float for p in st["persons"] for v in p["box"])
    finally:
        pc.close()


# ---------------------------------------------------------------- the pipeline's use of the check
from edgewatch.config import Settings  # noqa: E402

from test_emotion import FakeCamera, FakeDetector, FakeModel  # noqa: E402


def make_pipeline(monkeypatch, tmp_path, overrides=(), person_on=True, fake_person=True, model=None):
    from edgewatch.emotion import person
    from edgewatch.emotion import pipeline as P

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera())
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    if fake_person:
        monkeypatch.setattr(person, "OrtDetector", FakePersonDetector)
    if model is None:
        model = tmp_path / "yolov8n_320.onnx"
        model.write_bytes(b"\0" * 2048)
    on = [f"emotion.person_check.enabled=true", f"emotion.person_check.model={Path(model).as_posix()}"] if person_on else []
    s = Settings.load("configs/emotion.yaml", overrides=["emotion.describe.vlm=none", *on, *overrides], root=ROOT)
    return P.EmotionPipeline(s, run_dir=tmp_path / "run")


def test_the_pipeline_runs_the_person_check_beside_the_faces(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path)
    try:
        for i in range(30):
            calls = p.person.calls
            p.step(frame(i), i / 15)
            if i in (0, 8, 16, 24):
                wait_for(lambda: p.person.calls == calls + 1)
        st = p.state()
        assert st["person"]["count"] == 1 and st["person"]["calls"] == 4 and st["faces"]
        assert p.summary()["person_calls"] == 4
    finally:
        p.person.close()


def test_the_person_check_is_off_unless_a_profile_turns_it_on(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path, person_on=False)
    assert p.person is None
    p.run()
    assert p.state()["person"] is None
    assert not any(t.name == "person-check" for t in threading.enumerate())


def test_run_closes_an_enabled_person_check(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path)
    assert p.person.thread.is_alive()
    p.run()
    assert not p.person.thread.is_alive()


def test_an_invalid_person_model_never_stops_the_faces(monkeypatch, tmp_path):
    pointer = tmp_path / "yolov8n_320.onnx"
    pointer.write_text(LFS_POINTER)
    p = make_pipeline(monkeypatch, tmp_path, fake_person=False, model=pointer)
    summary = p.run()
    assert summary["frames"] == 60 and summary["faces_seen"] == 1
    assert p.state()["person"]["error"].startswith("model failed to load")


def test_state_reports_the_vision_settings_that_took_effect(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path, overrides=["emotion.score_threshold=0.7", "emotion.min_face_px=34",
                                                        "emotion.opencv_threads=1", "camera.fps=15", "camera.enforce_fps=true"])
    try:
        st = p.state()
        keys = ("score_threshold", "min_face_px", "opencv_threads", "camera_fps", "enforce_fps")
        assert {k: st["settings"][k] for k in keys} == {"score_threshold": 0.7, "min_face_px": 34, "opencv_threads": 1,
                                                        "camera_fps": 15, "enforce_fps": True}
        assert st["capped"] == 0
    finally:
        p.person.close()


def test_the_person_model_path_is_read_from_the_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    p = make_pipeline(monkeypatch, tmp_path, model="models/yolo/yolov8n_320.onnx")
    try:
        assert p.person.model_path == ROOT / "models" / "yolo" / "yolov8n_320.onnx"
    finally:
        p.person.close()
