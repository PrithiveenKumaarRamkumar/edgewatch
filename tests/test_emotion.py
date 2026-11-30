"""Emotion profile: deepface's preprocessing written out step by step, face tracks and their events, the
pipeline and its dashboard with a fake camera, detector and classifier, and the real models when installed.
The comparison with the deepface package itself is `python -m edgewatch emotion check` (docs/EMOTION.md)."""
from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.emotion import classifier as C
from edgewatch.emotion.faces import Face, eye_angle, face_crop
from edgewatch.emotion.tracking import FaceTracker, iou

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "emotion"


def deepface_steps(crop: np.ndarray) -> np.ndarray:
    """DeepFace.analyze's preprocessing for the emotion model, transcribed from deepface 0.0.104:
    detection.extract_faces (/255), preprocessing.resize_image (224, black padding), and
    EmotionClient._preprocess_image (BGR2GRAY, 48x48)."""
    import cv2

    img = crop / 255
    target = (224, 224)
    factor = min(target[0] / img.shape[0], target[1] / img.shape[1])
    img = cv2.resize(img, (max(1, int(img.shape[1] * factor)), max(1, int(img.shape[0] * factor))))
    d0, d1 = target[0] - img.shape[0], target[1] - img.shape[1]
    img = np.pad(img, ((d0 // 2, d0 - d0 // 2), (d1 // 2, d1 - d1 // 2), (0, 0)), "constant")
    if img.shape[0:2] != target:
        img = cv2.resize(img, target)
    img = np.asarray(img, dtype=np.float32)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (48, 48))


@pytest.mark.parametrize("shape", [(120, 80), (64, 200), (224, 224), (301, 300), (37, 41)])
def test_preprocess_is_deepfaces(shape):
    crop = np.random.default_rng(sum(shape)).integers(0, 256, (*shape, 3), dtype=np.uint8)
    got = C.preprocess(crop)
    assert got.shape == (48, 48) and got.dtype == np.float32 and 0.0 <= got.min() and got.max() <= 1.0
    assert np.array_equal(got, deepface_steps(crop))


def test_face_crop_expand_and_align():
    img = np.random.default_rng(3).integers(0, 256, (400, 400, 3), dtype=np.uint8)
    f = Face((100, 100, 120, 140), 0.9, ((140.0, 150.0), (200.0, 180.0)))
    assert abs(eye_angle(f) - math.degrees(math.atan2(30, 60))) < 1e-9
    assert np.array_equal(face_crop(img, f, align=False), img[100:240, 100:220])
    assert face_crop(img, f, align=True).shape == (140, 120, 3)
    assert face_crop(img, f, expand_percentage=20, align=False).shape == (168, 144, 3)  # as DeepFace.analyze grows it
    level = Face((100, 100, 120, 140), 0.9, ((140.0, 150.0), (200.0, 150.0)))
    assert np.abs(face_crop(img, level).astype(int) - img[100:240, 100:220]).mean() < 1.0  # eyes level: no rotation


def probs(emotion: str, peak: float = 0.7) -> np.ndarray:
    p = np.full(7, (1 - peak) / 6)
    p[C.EMOTIONS.index(emotion)] = peak
    return p


def feed(tracker, track, plan, t0=0.0, hz=15):
    """plan: [(emotion, seconds)] -> (end time, events)"""
    t, events = t0, []
    for emotion, secs in plan:
        for _ in range(int(round(secs * hz))):
            events += tracker.classified(track, probs(emotion), t)
            t += 1 / hz
    return t, events


def one_track(tracker):
    (tr, _), = tracker.match([Face((10, 10, 100, 100), 0.9)], 0.0)
    return tr


def test_a_new_emotion_must_hold_before_it_counts():
    tk = FaceTracker({"smoothing_s": 0.5, "hold_s": 0.8})
    tr = one_track(tk)
    t, ev = feed(tk, tr, [("neutral", 2.0)])
    assert [(e.type, e.details["to"]) for e in ev] == [("emotion_change", "neutral")]
    t, ev = feed(tk, tr, [("happy", 0.3), ("neutral", 1.0)], t)
    assert ev == []                                    # a 0.3 s flicker never shows
    t_happy = t
    t, ev = feed(tk, tr, [("happy", 2.0)], t)
    assert [e.details["to"] for e in ev] == ["happy"]
    assert 0.8 <= ev[0].t - t_happy <= 1.4             # smoothing (~0.35 s) + hold (0.8 s)
    assert tr.dominant == "happy" and tr.confidence() > 0.6


def test_check_in_after_a_negative_streak_once_per_cooldown():
    tk = FaceTracker({"smoothing_s": 0.5, "hold_s": 0.8, "checkin_after_s": 10, "checkin_cooldown_s": 60})
    tr = one_track(tk)
    t, ev = feed(tk, tr, [("sad", 6.0), ("angry", 6.0)])
    checks = [e for e in ev if e.type == "checkin"]
    assert len(checks) == 1 and 9.9 <= checks[0].t <= 10.6
    assert checks[0].details["streak"] == ["sad", "angry"] and checks[0].details["emotion"] == "angry"
    t, ev = feed(tk, tr, [("sad", 20.0)], t)
    assert not [e for e in ev if e.type == "checkin"]  # within the 60 s cooldown
    t, ev = feed(tk, tr, [("happy", 3.0)], t)
    assert tr.negative_since is None and tr.negative_seen == []


def test_face_tracks_follow_faces_and_report_entering_and_leaving():
    tk = FaceTracker({"enter_after_s": 0.5, "max_missed_s": 1.0})
    events, ids = [], set()
    for i in range(15):                                 # 1 s at 15 fps, face A drifting
        t = i / 15
        for tr, _ in tk.match([Face((100 + 2 * i, 80, 90, 110), 0.9)], t):
            ids.add(tr.id)
        events += tk.lifecycle(t)
    assert len(ids) == 1 and [e.type for e in events] == ["face_entered"]
    pairs = tk.match([Face((128, 80, 90, 110), 0.9), Face((400, 60, 80, 100), 0.9)], 1.0)
    assert len({tr.id for tr, _ in pairs}) == 2 and min(tr.id for tr, _ in pairs) == min(ids)
    left = tk.lifecycle(2.2)
    assert [e.type for e in left] == ["face_left"] and left[0].track_id == min(ids)
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1 / 3)


# ---------------------------------------------------------------- the pipeline and dashboard, faked models

class FakeCamera:
    name, dropped = "fake-camera", 0

    def __init__(self, n=60, walls=None, ts=None):
        self.n, self.i, self.walls, self.ts = n, 0, walls, ts

    def read(self):
        from edgewatch.camera import Frame

        if self.i >= self.n:
            return None
        f = Frame(np.full((360, 640, 3), 40, np.uint8), self.ts[self.i] if self.ts else self.i / 15, self.walls[self.i] if self.walls else 0.0, self.i)
        self.i += 1
        return f

    def close(self):
        pass


class FakeDetector:
    name = "fake-faces"

    def detect(self, img):
        return [Face((250, 100, 120, 140), 0.95, ((290.0, 150.0), (330.0, 152.0)))]


class FakeModel:
    name = "fake-emotion"

    def predict(self, crops):
        return np.stack([probs("sad", 0.8) for _ in crops])


@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    from edgewatch.emotion import pipeline as P

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera())
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    s = Settings.load("configs/emotion.yaml", root=ROOT)
    s.pipeline["emotion"].update({"checkin_after_s": 2.0, "describe": {"vlm": "none"}})
    return P.EmotionPipeline(s, run_dir=tmp_path / "run")


def test_pipeline_streams_events_and_check_ins(fake_pipeline):
    summary = fake_pipeline.run()
    assert summary["frames"] == 60 and summary["events"]["face_entered"] == 1
    assert summary["events"]["checkin"] == 1 and summary["events"]["emotion_change"] == 1
    st = fake_pipeline.state()
    assert st["faces"][0]["dominant"] == "sad" and st["primary"] == st["faces"][0]["id"]
    assert st["timeline"] and st["timeline"][-1][2] == "sad" and st["emotions"] == list(C.EMOTIONS)
    assert st["prompts"][-1]["text"] == "You seem sad. Is everything alright?"
    lines = (fake_pipeline.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["type"] for x in lines].count("checkin") == 1
    assert fake_pipeline.wait_frame(-1, timeout=0)[0][:2] == b"\xff\xd8"  # the annotated stream frame is a JPEG


def test_state_frame_wall(fake_pipeline):
    assert fake_pipeline.state()["frame_wall"] is None
    seen = []
    detect = fake_pipeline.detector.detect

    def spy(img):  # runs inside step(): the state still describes the previous frame
        seen.append(fake_pipeline.state()["frame_wall"])
        return detect(img)

    fake_pipeline.detector.detect = spy
    fake_pipeline.camera = FakeCamera(3, walls=[1000.0, 1000.1, 1000.2])
    fake_pipeline.run()
    assert seen == [None, 1000.0, 1000.1]
    assert fake_pipeline.state()["frame_wall"] == 1000.2


def test_state_has_the_real_picture_size_and_the_camera_mode(fake_pipeline):
    """iro tracks faces in the picture /state names (frame_size, [w, h]); the camera's read-back mode goes with it."""
    assert fake_pipeline.state()["frame_size"] is None
    cam = FakeCamera(2)
    cam.mode = {"backend": "V4L2", "fourcc": "MJPG", "width": 640, "height": 360, "driver_fps": 30.0, "mismatch": None}
    fake_pipeline.camera = cam
    fake_pipeline.run()
    st = fake_pipeline.state()
    assert st["frame_size"] == [640, 360]
    assert st["camera_mode"]["fourcc"] == "MJPG"


def test_state_late_counts_gaps_on_live_cameras(fake_pipeline):
    # 15 fps: a gap over 1.5 / 15 = 0.1 s is a lost frame. 0 -> 0.066 -> 0.2 -> 0.266: one late frame.
    fake_pipeline._late_gap, fake_pipeline.late = 1.5 / 15, 0
    fake_pipeline.camera = FakeCamera(4, ts=[0.0, 0.066, 0.2, 0.266])
    fake_pipeline.run()
    assert fake_pipeline.state()["late"] == 1


def test_state_late_is_none_without_camera_fps_or_for_files(fake_pipeline, monkeypatch):
    from edgewatch.emotion import pipeline as P

    assert fake_pipeline.state()["late"] == 0  # a live camera with camera.fps set
    s = fake_pipeline.settings
    s.pipeline["camera"]["fps"] = None
    assert P.EmotionPipeline(s, run_dir=fake_pipeline.run_dir / "b").state()["late"] is None
    s.pipeline["camera"]["fps"] = 15
    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: type("C", (), {"name": "file:x.mp4"})())
    assert P.EmotionPipeline(s, run_dir=fake_pipeline.run_dir / "c").state()["late"] is None


def test_dashboard_serves_the_emotion_page_and_state(fake_pipeline):
    from edgewatch.api import EMOTION_DASHBOARD, serve

    fake_pipeline.run()
    srv = serve(fake_pipeline, "127.0.0.1", 0, dashboard=EMOTION_DASHBOARD)
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "EDGEWATCH · EMOTION" in page
        st = json.loads(urllib.request.urlopen(base + "/state").read())
        assert st["faces"][0]["dominant"] == "sad" and st["classifier"] == "fake-emotion"
        assert json.loads(urllib.request.urlopen(base + "/incidents").read()) == []
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- the real models, when installed

@pytest.mark.skipif(not (MODELS / "facial_expression_model_weights.onnx").exists(), reason="emotion models not installed")
def test_real_models_load_and_answer():
    from edgewatch.emotion.faces import YuNetDetector

    m = C.EmotionModel(MODELS / "facial_expression_model_weights.onnx")
    rng = np.random.default_rng(0)
    p = m.predict([rng.integers(0, 256, (120, 100, 3), dtype=np.uint8), rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)])
    assert p.shape == (2, 7) and np.allclose(p.sum(axis=1), 1.0)
    assert YuNetDetector(MODELS / "face_detection_yunet_2023mar.onnx").detect(np.zeros((480, 640, 3), np.uint8)) == []
