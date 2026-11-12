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
    assert len(CONFIGS) == 5
    for path in CONFIGS:
        e = Settings.load(path, root=ROOT).pipeline["emotion"]
        assert e["detector"] in ("yunet", "mediapipe", "ultraface", "retinaface", "yoloface"), path.name
        assert e["backend"] == "catalog" and e["model"] in CLASSIFIERS, path.name


def test_iro_settings_are_the_camera_services_overrides():
    import re

    unit = (ROOT / "iro-autonomy" / "systemd" / "iro-perception.service").read_text(encoding="utf-8")
    assert sorted(vision_e2e.IRO_SETTINGS) == sorted(re.findall(r"--set (\S+)", unit))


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
