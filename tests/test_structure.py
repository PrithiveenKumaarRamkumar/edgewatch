"""The facial structure view (emotion.structure): drawing and movement with a fake backend, the worker thread,
the pipeline / API switch, and the real backends on a blank frame when their models are installed."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.emotion import structure as S

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "emotion"


class FakeMesh:
    name = "fake mesh"

    def __init__(self, models_dir, max_faces=2):
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        dx = 4.0 * self.calls  # the face drifts right
        pts = np.array([[200 + dx, 150], [260 + dx, 150], [230 + dx, 190], [205 + dx, 220], [255 + dx, 220]], np.float32)
        return [S.FaceShape((190 + dx, 120, 80, 120), pts, [(0, 2), (1, 2)], metrics={"roll": 0.0})]


@pytest.fixture
def fake_backend(monkeypatch):
    monkeypatch.setitem(S.BACKENDS, "fake", FakeMesh)
    monkeypatch.setattr(S, "ensure_files", lambda d, b: [])


def test_step_draws_and_measures_movement(fake_backend):
    v = S.StructureView({"backend": "fake", "fps": 100, "detect_max_side": 1000}, MODELS)
    try:
        img = np.full((360, 480, 3), 60, np.uint8)
        v.step(img, 0.0)
        assert v.jpeg[:2] == b"\xff\xd8" and "motion" not in v.faces[0]   # nothing to compare with yet
        v.step(img, 0.1)
        assert v.faces[0]["motion"] == pytest.approx(40 / 80, abs=0.01)   # 4 px in 0.1 s = 40 px/s, face 80 px wide
        st = v.state()
        assert st["backend"] == "fake" and st["faces"][0]["points"] == 5 and st["error"] is None
    finally:
        v.close()


def test_worker_takes_the_newest_frame(fake_backend):
    v = S.StructureView({"backend": "fake", "fps": 50}, MODELS)
    try:
        img = np.zeros((240, 320, 3), np.uint8)
        for i in range(5):
            v.submit(img, i * 0.02)
        deadline = time.time() + 5
        while v.seq < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert v.seq >= 1 and v.backend.calls <= 2  # five submissions, at most two passes
    finally:
        v.close()


def test_unknown_backend_is_refused():
    with pytest.raises(ValueError):
        S.files_for("dlib")


def test_pipeline_switch_and_api(fake_backend, monkeypatch, tmp_path):
    from test_emotion import FakeCamera, FakeDetector, FakeModel

    from edgewatch.api import EMOTION_DASHBOARD, serve
    from edgewatch.emotion import pipeline as P

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera())
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    s = Settings.load("configs/emotion.yaml", root=ROOT)
    off = P.EmotionPipeline(s, run_dir=tmp_path / "off")
    assert off.structure is None and off.state()["structure"] is None
    on = P.EmotionPipeline(s, run_dir=tmp_path / "on", structure="fake")
    on.structure.step(np.zeros((360, 640, 3), np.uint8), 0.0)  # deterministic: one pass now
    srv = serve(on, "127.0.0.1", 0, dashboard=EMOTION_DASHBOARD)
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        assert urllib.request.urlopen(base + "/structure.jpg").read()[:2] == b"\xff\xd8"
        assert json.loads(urllib.request.urlopen(base + "/state").read())["structure"]["backend"] == "fake"
        assert "structure-fig" in urllib.request.urlopen(base + "/").read().decode("utf-8")
    finally:
        srv.shutdown()
        on.run()   # closes the structure worker too
    srv2 = serve(off, "127.0.0.1", 0, dashboard=EMOTION_DASHBOARD)
    try:
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{srv2.server_address[1]}/structure.jpg")
    finally:
        srv2.shutdown()


@pytest.mark.parametrize("backend,files", [("mtcnn", ["mtcnn_pnet.onnx"]), ("haar", ["haarcascade_smile.xml"]),
                                           ("mediapipe", ["face_landmarker.task"])])
def test_real_backends_on_a_blank_frame(backend, files):
    if not all((MODELS / f).exists() for f in files):
        pytest.skip(f"{backend} models not installed")
    if backend == "mediapipe":
        pytest.importorskip("mediapipe")
    if backend == "haar":
        import cv2

        if not hasattr(cv2, "CascadeClassifier"):
            pytest.skip("OpenCV without contrib")
    b = S.BACKENDS[backend](MODELS, 2)
    try:
        assert b.detect(np.zeros((360, 480, 3), np.uint8)) == []
    finally:
        if hasattr(b, "close"):
            b.close()
