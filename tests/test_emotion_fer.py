"""FER-Plus flavour (configs/emotion_fer.yaml): the classifier's preprocessing and softmax on a stand-in ONNX
graph, the pipeline with 8 labels (contempt), and MediaPipe + the converted model when installed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.emotion.classifier import FERPLUS_LABELS, FerPlusModel, preprocess_ferplus

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "emotion"


@pytest.fixture
def mean_model(tmp_path):
    """A stand-in for the FER-Plus graph: (n, 48, 48, 1) -> 8 logits = the image mean times 0..7, so the
    answer can be computed by hand from preprocess_ferplus."""
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T = onnx.helper, onnx.TensorProto
    w = onnx.numpy_helper.from_array(np.arange(8, dtype=np.float32)[None, :] / 2304.0, "w")
    graph = h.make_graph(
        [h.make_node("Flatten", ["x"], ["f"], axis=1),
         h.make_node("MatMul", ["f", "ones"], ["s"]), h.make_node("MatMul", ["s", "w"], ["logits"])],
        "mean", [h.make_tensor_value_info("x", T.FLOAT, ["n", 48, 48, 1])],
        [h.make_tensor_value_info("logits", T.FLOAT, ["n", 8])],
        initializer=[onnx.numpy_helper.from_array(np.ones((2304, 1), np.float32), "ones"), w])
    p = tmp_path / "mean.onnx"
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 10  # what onnxruntime 1.31 reads (onnx 1.23 writes 14)
    onnx.save(model, str(p))
    return p


def test_preprocess_is_gray_48_unit_range():
    crop = np.random.default_rng(0).integers(0, 256, (300, 260, 3), dtype=np.uint8)
    x = preprocess_ferplus(crop)
    assert x.shape == (48, 48) and x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1


def test_ferplus_model_applies_softmax_to_logits(mean_model):
    m = FerPlusModel(mean_model)
    crops = [np.full((90, 80, 3), v, np.uint8) for v in (0, 128, 255)]
    p = m.predict(crops)
    assert p.shape == (3, 8) and np.allclose(p.sum(axis=1), 1.0)
    z = np.array([preprocess_ferplus(c).mean() for c in crops])[:, None] * np.arange(8)
    want = np.exp(z - z.max(axis=1, keepdims=True))
    assert np.allclose(p, want / want.sum(axis=1, keepdims=True), atol=1e-5)
    assert m.labels[0] == "neutral" and m.labels[-1] == "contempt" and len(set(m.labels)) == 8


def test_pipeline_uses_the_classifiers_labels(monkeypatch, tmp_path):
    from test_emotion import FakeCamera, FakeDetector

    from edgewatch.emotion import pipeline as P

    class Contempt:
        name, labels = "fake-ferplus", FERPLUS_LABELS

        def predict(self, crops):
            p = np.full((len(crops), 8), 0.02)
            p[:, 7] = 0.86
            return p

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera())
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: Contempt())
    pipe = P.EmotionPipeline(Settings.load("configs/emotion_fer.yaml", root=ROOT), run_dir=tmp_path / "run")
    pipe.run()
    st = pipe.state()
    assert st["emotions"] == list(FERPLUS_LABELS) and st["faces"][0]["dominant"] == "contempt"
    assert set(st["faces"][0]["emotions"]) == set(FERPLUS_LABELS)
    assert "checkin" not in pipe.summary()["events"]  # contempt is not in the negative set


@pytest.mark.skipif(not (MODELS / "ferplus_pd.onnx").exists() or not (MODELS / "blaze_face_short_range.tflite").exists(),
                    reason="FER-Plus / BlazeFace models not installed")
def test_real_mediapipe_and_ferplus():
    pytest.importorskip("mediapipe")
    from edgewatch.emotion.faces import MediaPipeDetector

    assert MediaPipeDetector(MODELS / "blaze_face_short_range.tflite").detect(np.zeros((480, 640, 3), np.uint8)) == []
    p = FerPlusModel(MODELS / "ferplus_pd.onnx").predict([np.random.default_rng(1).integers(0, 256, (120, 100, 3), dtype=np.uint8)])
    assert p.shape == (1, 8) and abs(p.sum() - 1) < 1e-6


def test_negative_labels_the_model_lacks_are_dropped_with_a_warning(capsys):
    from edgewatch.emotion.tracking import FaceTracker

    tk = FaceTracker({"negative": ["sad", "anger", "contempt"]})  # deepface labels: no "anger", no "contempt"
    assert tk.negative == ("sad",) and "anger" in capsys.readouterr().err
    assert FaceTracker({"negative": ["sad", "contempt"]}, labels=FERPLUS_LABELS).negative == ("sad", "contempt")


def test_install_fetches_only_what_the_profile_uses():
    from edgewatch.emotion.faces import needed_files

    assert needed_files({"detector": "yunet", "backend": "onnx"}) == ["emotion", "yunet"]
    assert needed_files({"detector": "mediapipe", "backend": "ferplus"}) == ["blazeface"]
    assert needed_files({"detector": "haar", "backend": "deepface"}) == ["haar_face", "haar_eye"]


def test_relative_ferplus_path_resolves_against_the_settings_root(mean_model):
    from edgewatch.emotion.classifier import make_classifier

    m = make_classifier({"backend": "ferplus", "ferplus_model": mean_model.name}, "unused", root=mean_model.parent)
    assert m.name == "fer-plus (onnx)"


def test_bench_states_dump_what_state_serves_every_interval(tmp_path):
    """emotion bench --states: /state snapshots at clip-time intervals, with the picture size."""
    import json

    import numpy as np

    from edgewatch.emotion.bench import record_states

    class FakePipe:
        now_t = 0.0

        def step(self, img, frame_t):
            self.now_t = frame_t
            return []

        def state(self):
            return {"t": self.now_t, "faces": [{"id": 1, "emotions": {"happy": 0.9}}], "events": [],
                    "timeline": [1, 2], "settings": {}}

    p = FakePipe()
    f = record_states(p, tmp_path / "states.jsonl", every_s=0.2)
    for i in range(10):  # 10 frames at 0.1 s
        p.step(np.zeros((48, 64, 3), np.uint8), i * 0.1)
    f.close()
    rows = [json.loads(line) for line in (tmp_path / "states.jsonl").read_text().splitlines()]
    assert [round(r["t"], 1) for r in rows] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert rows[0]["frame_size"] == [64, 48] and "timeline" not in rows[0] and rows[0]["faces"][0]["id"] == 1
