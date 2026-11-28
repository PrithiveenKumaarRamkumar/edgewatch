from pathlib import Path

import pytest

from edgewatch.config import Settings
from edgewatch.emotion import verify

ROOT = Path(__file__).resolve().parents[1]


class FakeDetector:
    name = "fake-faces"

    def detect(self, img):
        assert img.shape == (480, 640, 3)
        return []


class FakeModel:
    name = "fake-emotion"

    def predict(self, crops):
        assert len(crops) == 1 and crops[0].shape == (48, 48, 3)
        return [[1.0]]


def settings():
    return Settings.load("configs/iro_fer.yaml", root=ROOT)


def test_verify_loads_and_runs_the_profiles_models(monkeypatch):
    monkeypatch.setattr(verify, "make_detector", lambda ecfg, models_dir: FakeDetector())
    monkeypatch.setattr(verify, "make_classifier", lambda ecfg, models_dir, root=None: FakeModel())
    ok, lines = verify.verify_models(settings())
    assert ok and lines == ["ok    face detector fake-faces", "ok    emotion model fake-emotion"]


def test_verify_reports_a_model_that_wont_load(monkeypatch):
    def boom(ecfg, models_dir):
        raise RuntimeError("bad onnx")

    monkeypatch.setattr(verify, "make_detector", boom)
    monkeypatch.setattr(verify, "make_classifier", lambda ecfg, models_dir, root=None: FakeModel())
    ok, lines = verify.verify_models(settings())
    assert not ok
    assert lines[0] == "FAIL  face detector: RuntimeError: bad onnx"
    assert lines[1].startswith("ok    emotion model")


def test_verify_passes_on_iros_fer_plus_profile():
    models = ROOT / "models" / "emotion"
    for f in ("ferplus_pd.onnx", "face_detection_yunet_2023mar.onnx"):
        if not (models / f).is_file() or (models / f).stat().st_size < 100_000:
            pytest.skip(f"{f} is not installed")
    ok, lines = verify.verify_models(settings())
    assert ok, lines
