"""The catalog's spec-driven ONNX classifier: preprocessing from the spec, softmax or renormalise, one face per
run for fixed-batch graphs, aligned crops, `backend: catalog`, and the pipeline's crop hook. Stand-in graphs only."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.faces import Face
from edgewatch.emotion.onnx_classifier import SpecClassifier, classifier_for, preprocess_spec

ROOT = Path(__file__).resolve().parents[1]
SPECS = [s for s in CLASSIFIERS.values() if s.builtin is None]


def stand_in(path: Path, shape: list, k: int, softmax: bool = False) -> Path:
    """A graph whose logits = mean(input) x [0..k-1], for any input shape with `shape`'s rank and static
    trailing dims (the batch dim may be "n" or 1)."""
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T = onnx.helper, onnx.TensorProto
    feat = int(np.prod(shape[1:]))
    w = onnx.numpy_helper.from_array(np.arange(k, dtype=np.float32)[None, :] / feat, "w")
    nodes = [h.make_node("Flatten", ["x"], ["f"], axis=1), h.make_node("MatMul", ["f", "ones"], ["s"]),
             h.make_node("MatMul", ["s", "w"], ["z"])]
    nodes.append(h.make_node("Softmax", ["z"], ["out"], axis=1) if softmax else h.make_node("Identity", ["z"], ["out"]))
    graph = h.make_graph(nodes, "mean", [h.make_tensor_value_info("x", T.FLOAT, shape)],
                         [h.make_tensor_value_info("out", T.FLOAT, [shape[0], k])],
                         initializer=[onnx.numpy_helper.from_array(np.ones((feat, 1), np.float32), "ones"), w])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 10  # what onnxruntime 1.31 reads (onnx 1.23 writes 14)
    onnx.save(model, str(path))
    return path


def spec_for(tmp_path, base="mobilenetv3_small", softmax=False, **over):
    """A catalog spec with its file name pointed at a stand-in graph written to tmp_path."""
    s = CLASSIFIERS[base]
    s = replace(s, **over)
    c = 1 if s.colour == "grey" else 3
    shape = ["n", c, s.size_px, s.size_px] if s.layout == "nchw" else ["n", s.size_px, s.size_px, c]
    if s.batch1:
        shape[0] = 1
    stand_in(tmp_path / s.file.name, shape, len(s.labels), softmax)
    return replace(s, file=replace(s.file, sha256=None, size=None))


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.key)
@pytest.mark.parametrize("shape", [(96, 96, 3), (8, 8, 3)])
def test_preprocess_spec_shapes_and_ranges(spec, shape):
    crop = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    x = preprocess_spec(spec, [crop, crop])
    c = 1 if spec.colour == "grey" else 3
    s = spec.size_px
    assert x.dtype == np.float32
    assert x.shape == ((2, c, s, s) if spec.layout == "nchw" else (2, s, s, c))
    assert np.isfinite(x).all()
    if spec.key == "ferplus_vgg13":
        assert x.max() <= 255


def test_preprocess_spec_colour_orders():
    crop = np.zeros((20, 20, 3), np.uint8)
    crop[..., 0] = 200  # blue in BGR
    rgb = preprocess_spec(replace(CLASSIFIERS["mobilefacenet"], scale=1.0, mean=(0, 0, 0), std=(1, 1, 1)), [crop])
    assert rgb[0, 2].mean() == 200 and rgb[0, 0].mean() == 0  # BGR -> RGB: blue ends in channel 2
    g3 = preprocess_spec(replace(CLASSIFIERS["mobilenetv3_small"], scale=1.0, mean=(0, 0, 0), std=(1, 1, 1)), [crop])
    assert np.array_equal(g3[0, 0], g3[0, 1]) and np.array_equal(g3[0, 1], g3[0, 2])


def test_spec_classifier_softmaxes_logits_and_renormalises_probs(tmp_path):
    spec = spec_for(tmp_path, outputs="logits")
    m = SpecClassifier(spec, tmp_path)
    assert m.name == spec.title + " (onnx)" and m.labels == spec.labels and m.spec is spec and m.load_s >= 0
    crops = [np.full((90, 80, 3), v, np.uint8) for v in (0, 128, 255)]
    p = m.predict(crops)
    k = len(spec.labels)
    assert p.shape == (3, k) and np.allclose(p.sum(axis=1), 1.0)
    z = np.array([preprocess_spec(spec, [c]).mean() for c in crops])[:, None] * np.arange(k)
    want = np.exp(z - z.max(axis=1, keepdims=True))
    assert np.allclose(p, want / want.sum(axis=1, keepdims=True), atol=1e-5)

    d2 = tmp_path / "probs"
    d2.mkdir()
    pm = SpecClassifier(spec_for(d2, outputs="probs", softmax=True), d2)
    assert np.allclose(pm.predict(crops).sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(pm.predict(crops), p, atol=1e-5)  # a softmax in the graph, none outside: same numbers


def test_batch1_graph_is_fed_one_face_at_a_time(tmp_path):
    spec = spec_for(tmp_path, base="ferplus_vgg13")
    assert spec.batch1
    p = SpecClassifier(spec, tmp_path).predict([np.full((70, 70, 3), v, np.uint8) for v in (10, 100, 200)])
    assert p.shape == (3, len(spec.labels)) and np.allclose(p.sum(axis=1), 1.0)
    assert not np.allclose(p[0], p[2])  # each row is its own face's answer


def test_tiny_and_thin_crops_still_answer(tmp_path):
    m = SpecClassifier(spec_for(tmp_path), tmp_path)
    rng = np.random.default_rng(1)
    p = m.predict([rng.integers(0, 256, (8, 8, 3), dtype=np.uint8), rng.integers(0, 256, (2, 300, 3), dtype=np.uint8)])
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1.0)
    assert m.predict([]).shape == (0, len(m.labels))


def test_five_point_spec_aligns_with_landmarks_and_falls_back_without(tmp_path):
    img = np.random.default_rng(2).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    m = SpecClassifier(spec_for(tmp_path, base="mobilefacenet"), tmp_path)
    lm = ((290.0, 150.0), (330.0, 152.0), (310.0, 175.0), (292.0, 195.0), (328.0, 196.0))
    assert m.crop(img, Face((250, 100, 120, 140), 0.9, None, lm)).shape == (112, 112, 3)
    assert m.crop(img, Face((250, 100, 120, 140), 0.9)).shape == (140, 120, 3)
    plain = SpecClassifier(spec_for(tmp_path, base="mobilenetv3_small"), tmp_path)
    assert plain.spec.align == "crop" and not hasattr(plain, "crop")


def test_five_point_crop_falls_back_to_the_box_when_the_landmarks_coincide(tmp_path):
    img = np.random.default_rng(4).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    m = SpecClassifier(spec_for(tmp_path, base="mobilefacenet"), tmp_path)
    assert m.crop(img, Face((250, 100, 120, 140), 0.9, None, ((300.0, 150.0),) * 5)).shape == (140, 120, 3)


def test_make_classifier_catalog_backend(tmp_path, monkeypatch):
    import edgewatch.emotion.catalog as cat
    from edgewatch.emotion.classifier import make_classifier

    spec = spec_for(tmp_path, base="hsemotion_b0")  # the stand-in carries the real file name, minus its digest
    monkeypatch.setitem(cat.CLASSIFIERS, "hsemotion_b0", spec)
    m = make_classifier({"backend": "catalog", "model": "hsemotion_b0", "threads": 2}, tmp_path)
    assert isinstance(m, SpecClassifier) and m.labels == spec.labels
    with pytest.raises(ValueError, match="mobilefacenet"):
        make_classifier({"backend": "catalog", "model": "nope"}, tmp_path)
    with pytest.raises(FileNotFoundError, match="train_fer_cnn.py"):
        make_classifier({"backend": "catalog", "model": "mobilenetv3_small"}, tmp_path)
    with pytest.raises(FileNotFoundError, match="emotion install --catalog"):
        make_classifier({"backend": "catalog", "model": "mobilefacenet"}, tmp_path)


def test_loading_neither_hashes_nor_deletes_the_file(tmp_path, monkeypatch):
    """Downloads are verified by fetch (emotion install --catalog, the prepare phase); loading only needs the file,
    so a user's own file of that name is loaded, never deleted, and the hash costs nothing in load_s."""
    import edgewatch.emotion.catalog as cat

    spec = spec_for(tmp_path)
    other = replace(spec, file=replace(spec.file, size=1, sha256="0" * 64))
    monkeypatch.setattr(cat, "sha256_file", lambda path: pytest.fail("hashed on load"))
    m = SpecClassifier(other, tmp_path)
    assert m.predict([np.zeros((20, 20, 3), np.uint8)]).shape == (1, len(spec.labels))
    assert (tmp_path / spec.file.name).exists()


def test_a_graph_whose_output_width_is_not_the_label_count_is_refused(tmp_path):
    spec = spec_for(tmp_path)
    stand_in(tmp_path / spec.file.name, ["n", 3, spec.size_px, spec.size_px], len(spec.labels) - 2)
    with pytest.raises(ValueError, match="5 classes"):
        SpecClassifier(spec, tmp_path)


def test_classifier_for_builtins_use_the_existing_classes(tmp_path):
    with pytest.raises(FileNotFoundError, match="emotion install"):
        classifier_for("deepface", tmp_path)
    with pytest.raises(FileNotFoundError, match="convert_fer_model"):
        classifier_for("ferplus", tmp_path)


def test_pipeline_uses_the_classifiers_own_crop(monkeypatch, tmp_path):
    from test_emotion import FakeCamera, FakeDetector

    from edgewatch.emotion import pipeline as P

    calls = []

    class Own:
        name, labels = "fake-own-crop", ("angry", "happy")

        def crop(self, img, face):
            calls.append(face)
            return np.full((112, 112, 3), 90, np.uint8)

        def predict(self, crops):
            assert all(c.shape == (112, 112, 3) for c in crops)
            return np.tile([0.2, 0.8], (len(crops), 1))

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera(n=10))
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: Own())
    pipe = P.EmotionPipeline(Settings.load("configs/emotion.yaml", root=ROOT), run_dir=tmp_path / "run")
    pipe.run()
    assert len(calls) >= 1 and len(calls) == pipe.emo_ms.__len__()  # one face per frame here: one call per classification


@pytest.mark.parametrize("key", ["mobilefacenet", "mobilefacenet_int8", "hsemotion_b0", "ferplus_vgg13"])
def test_real_catalog_files_answer_with_probabilities(key):
    if not (ROOT / "models" / "emotion" / CLASSIFIERS[key].file.name).exists():
        pytest.skip(f"{key} not installed")
    m = classifier_for(key, ROOT / "models" / "emotion")
    p = m.predict([np.random.default_rng(3).integers(0, 256, (96, 80, 3), dtype=np.uint8)] * 2)
    assert p.shape == (2, len(m.labels)) and np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()
