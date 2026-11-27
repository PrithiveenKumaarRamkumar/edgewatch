"""End-to-end pipelines with IRO's camera settings: configs, the 4:3 clip and the person check."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from edgewatch.bench import vision_e2e
from edgewatch.bench.vision_data import make_clip_640x480
from edgewatch.config import Settings
from edgewatch.emotion.catalog import CLASSIFIERS

from test_emotion import FakeCamera, FakeDetector, FakeModel

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "vision").glob("*.yaml"))


def test_every_vision_config_loads_and_names_a_known_detector_and_model():
    assert len(CONFIGS) == 7
    for path in CONFIGS:
        e = Settings.load(path, root=ROOT).pipeline["emotion"]
        assert e["detector"] in ("yunet", "mediapipe", "ultraface", "retinaface", "yoloface"), path.name
        assert e["backend"] == "catalog" and e["model"] in CLASSIFIERS, path.name


@pytest.mark.parametrize("name,detector", [("yunet07_ferplus", "yunet"), ("retinaface07_ferplus", "retinaface")])
def test_the_proposed_pairs_are_iros_fer_plus_profile_with_another_detector_at_0_7(name, detector):
    e = Settings.load(ROOT / "configs" / "vision" / f"{name}.yaml", root=ROOT).pipeline["emotion"]
    fer = Settings.load(ROOT / "configs" / "emotion_fer.yaml", root=ROOT).pipeline["emotion"]
    assert (e["detector"], e["score_threshold"], e["model"]) == (detector, 0.7, "ferplus")
    assert e["negative"] == fer["negative"] and e["expand_percentage"] == fer["expand_percentage"]


def test_a_video_file_can_be_paced_at_the_cameras_rate_instead_of_its_own(tmp_path):
    from edgewatch.camera import OpenCVSource, open_camera

    clip = tmp_path / "clip15.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (64, 48))
    for i in range(4):
        w.write(np.full((48, 64, 3), i * 40, np.uint8))
    w.release()
    own, paced = OpenCVSource(str(clip), realtime=False), open_camera({"realtime_files": False, "file_fps": 30}, str(clip))
    try:
        assert [own.read().t for _ in range(3)] == pytest.approx([0, 1 / 15, 2 / 15])
        assert [paced.read().t for _ in range(3)] == pytest.approx([0, 1 / 30, 2 / 30]) and paced.fps == 30
    finally:
        own.close()
        paced.close()


def test_a_slow_reader_of_a_real_time_file_gets_skipped_frames_never_early_ones(tmp_path):
    """What the real-time rows rely on: every frame of the clip is either read or skipped, and a 15-fps clip paced at
    30 fps never delivers a frame before a 30-fps camera would."""
    import time

    from edgewatch.camera import OpenCVSource

    clip = tmp_path / "clip15.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    src = OpenCVSource(str(clip), realtime=True, drop_late=True, file_fps=30)     # 1 s of a 30-fps camera
    seen, t0 = [], None
    try:
        while (f := src.read()) is not None:
            now = time.perf_counter()
            t0 = now if t0 is None else t0
            seen.append((f.t, now - t0))
            time.sleep(0.08)                      # slower than the camera's 33 ms, so frames must be skipped
    finally:
        src.close()
    assert len(seen) + src.dropped == 30 and src.dropped > 0
    assert all(abs(t * 30 - round(t * 30)) < 1e-6 for t, _ in seen)              # on the 30-fps clock
    assert max(t for t, _ in seen) <= 29 / 30 + 1e-6                             # 1 s of camera, not the clip's 2 s
    assert all(wall >= t - 0.01 for t, wall in seen)                              # never ahead of it


def test_run_pipeline_in_real_time_plays_the_clip_at_its_pace_with_the_given_threads(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    seen, cams = [], []
    real_load = vision_e2e.Settings.load

    def load(config, overrides=(), root=None):
        seen.append(list(overrides))
        return real_load(config, overrides=overrides, root=root)

    monkeypatch.setattr(vision_e2e.Settings, "load", load)
    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: cams.append(dict(cfg)) or FakeCamera(5))
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    r = vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out",
                                realtime=True, opencv_threads=1, min_face_px=34)
    assert cams[0]["realtime_files"] is True and cams[0]["drop_late_frames"] is True     # a frame too late is skipped
    assert cams[0]["file_fps"] == 30                       # at IRO's camera rate, whatever the clip's own (15 fps)
    # YuNet runs on OpenCV's threads, the ONNX Runtime detectors (RetinaFace) on detector_threads: both get the count
    assert {"emotion.opencv_threads=1", "emotion.detector_threads=1", "emotion.min_face_px=34"} <= set(seen[0])
    assert (r["realtime"], r["opencv_threads"], r["min_face_px"], r["dropped"]) == (True, 1, 34, 0)
    assert r["cpu_s"] >= 0 and r["wall_s"] > 0
    r = vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out2")
    assert cams[1]["realtime_files"] is False                                  # throughput, as before
    assert (r["realtime"], r["opencv_threads"], r["min_face_px"]) == (False, 2, 40)   # IRO's 2 threads, the config's 40


# The camera service's --set list when the benchmark ran on IRO (2026-11-13). IRO's service now takes its settings from
# configs/iro_*.yaml (branch iro-companion); the benchmark keeps measuring these, so a rerun compares with 2026-11-13.
IRO_SETTINGS_2026_11_13 = [
    "camera.width=640", "camera.height=480", "camera.fps=30",
    "emotion.detect_max_side=320", "emotion.opencv_threads=2", "emotion.classify_fps=8",
    "incident.voice.enabled=false", "stream.fps=10", "stream.max_side=800",
]


def test_iro_settings_are_the_service_overrides_the_benchmark_measured():
    assert sorted(vision_e2e.IRO_SETTINGS) == sorted(IRO_SETTINGS_2026_11_13)


def test_make_clip_640x480_crops_to_4_3(tmp_path):
    src = tmp_path / "wide.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1280, 720))
    for _ in range(5):
        f = np.zeros((720, 1280, 3), np.uint8)
        f[:, :160] = f[:, -160:] = (0, 255, 0)          # bars outside the central 960x720
        f[260:460, 540:740] = (0, 0, 255)               # red square (BGR)
        w.write(f)
    w.release()
    out = make_clip_640x480(src, tmp_path / "out.mp4")
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    assert len(frames) == 5 and frames[0].shape == (480, 640, 3)
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10.0, abs=0.5)
    im = frames[0]
    assert im[240, 320, 2] > 200 and im[240, 320, 1] < 60       # red centre
    assert not ((im[:, :, 1] > 200) & (im[:, :, 2] < 80)).any()  # no green


def test_make_clip_640x480_refuses_a_writer_that_did_not_open(tmp_path, monkeypatch):
    src = tmp_path / "src.mp4"
    w = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for _ in range(3):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()

    class Unopened:                                  # what OpenCV gives back when it has no mp4v encoder
        def __init__(self, *a, **kw):
            pass

        def isOpened(self):
            return False

        def write(self, img):
            raise AssertionError("frames written to a writer that never opened")

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", Unopened)
    with pytest.raises(RuntimeError, match="mp4v"):
        make_clip_640x480(src, tmp_path / "out.mp4")


def test_run_pipeline_with_a_person_check_counts_calls(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    calls = []

    class CountingDetector:
        def __init__(self, path, **kw):
            self.kw = kw

        def detect(self, img):
            calls.append(img.shape)
            return type("R", (), {"detections": [], "pre_ms": 0.0, "infer_ms": 1.0, "post_ms": 0.0})()

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera(45))  # 3 s at 15 fps
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    monkeypatch.setattr(vision_e2e, "OrtDetector", CountingDetector)
    r = vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out",
                                person=tmp_path / "person.onnx")
    assert r["frames"] == 45 and abs(len(calls) - 6) <= 1
    assert len(r["person_ms"]) == len(calls) and r["person"].endswith("person.onnx")
    assert r["max_side"] == 320 and r["fps"] > 0 and r["config"].endswith("emotion.yaml")
    assert {"on_ac", "system_cpu_pct", "own_cpu_pct", "other_cpu_pct", "cpu_mhz"} <= set(r["loop"])  # around the run
    calls.clear()
    r = vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out2")
    assert calls == [] and r["person_ms"] == [] and r["person"] is None


def test_run_pipeline_runs_the_person_check_on_the_threads_it_is_given(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    made = []

    class Person:
        def __init__(self, path, threads):
            made.append(threads)

        def detect(self, img):
            return type("R", (), {"detections": [], "pre_ms": 0.0, "infer_ms": 1.0, "post_ms": 0.0})()

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera(5))
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    monkeypatch.setattr(vision_e2e, "OrtDetector", Person)

    def run(name, **kw):
        return vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / name,
                                       **kw)

    r = run("one", person=tmp_path / "person.onnx", realtime=True, opencv_threads=1, person_threads=1)
    assert made == [1] and r["person_threads"] == 1 and r["person_ms"]           # question 2: the check on 1 thread
    r = run("default", person=tmp_path / "person.onnx")
    assert made == [1, 2] and r["person_threads"] == 2                           # the throughput rows' 2, as before
    assert run("none")["person_threads"] is None and made == [1, 2]              # no check, no threads


def test_run_pipeline_samples_only_its_own_process_once_a_second(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    made, real = [], vision_e2e.Sampler

    def spy(*a, **kw):
        made.append((a, kw))
        return real(*a, **kw)

    monkeypatch.setattr(vision_e2e, "Sampler", spy)
    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera(5))
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out")
    assert made == [((), {"interval_s": 1.0, "children": False})]


def test_a_sampler_without_children_never_lists_them():
    from edgewatch.bench.sysmon import Sampler

    class Proc:
        def children(self, recursive=False):
            raise AssertionError("listed the process tree")

    s = Sampler(children=False)
    s.proc = Proc()
    assert s._tree() == [s.proc]


def test_run_pipeline_at_a_detectors_native_size_keeps_iros_settings(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    seen = []
    real_load = vision_e2e.Settings.load

    def load(config, overrides=(), root=None):
        seen.append(list(overrides))
        return real_load(config, overrides=overrides, root=root)

    monkeypatch.setattr(vision_e2e.Settings, "load", load)
    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera(5))
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    r = vision_e2e.run_pipeline(ROOT / "configs" / "emotion.yaml", tmp_path / "clip.mp4", ROOT, tmp_path / "out",
                                max_side=None)
    assert r["max_side"] is None
    sides = [o for o in seen[0] if o.startswith("emotion.detect_max_side=")]
    assert sides == ["emotion.detect_max_side=320"]           # IRO's own value only, never "None"
