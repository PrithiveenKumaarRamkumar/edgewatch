"""Static int8 copies: calibration faces come from Training rows only, a QDQ graph built from a stand-in
float graph still answers like it, and a fine-tuned float graph is checked against its training sidecar before
it is quantized. No model files."""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from edgewatch.bench.vision_data import FerData
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.classifier import EMOTIONS
from edgewatch.emotion.onnx_classifier import SpecClassifier
from edgewatch.emotion.quantize import calibration_faces, quantize_int8

ROOT = Path(__file__).resolve().parents[1]


def test_calibration_faces_come_from_training_rows_only():
    usage = np.array(["Training"] * 30 + ["PublicTest"] * 10 + ["PrivateTest"] * 10)
    pixels = np.zeros((50, 48, 48), np.uint8)
    pixels[:30] = 1
    data = FerData(pixels, np.zeros(50, np.int8), usage, np.zeros(50, np.int8))
    faces = calibration_faces(data, n=20, seed=3)
    assert faces.shape == (20, 48, 48) and faces.dtype == np.uint8
    assert (faces == 1).all()


def _float_graph(path):
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T, nh = onnx.helper, onnx.TensorProto, onnx.numpy_helper
    rng = np.random.default_rng(0)
    inits = [nh.from_array(rng.normal(size=(4, 1, 3, 3)).astype(np.float32), "cw"),
             nh.from_array(rng.normal(size=(4,)).astype(np.float32), "cb"),
             nh.from_array(np.abs(rng.normal(size=(4, 7))).astype(np.float32), "mw")]
    nodes = [h.make_node("Conv", ["x", "cw", "cb"], ["c"]), h.make_node("Relu", ["c"], ["r"]),
             h.make_node("GlobalAveragePool", ["r"], ["g"]), h.make_node("Flatten", ["g"], ["f"], axis=1),
             h.make_node("MatMul", ["f", "mw"], ["out"])]
    graph = h.make_graph(nodes, "tiny", [h.make_tensor_value_info("x", T.FLOAT, ["n", 1, 64, 64])],
                         [h.make_tensor_value_info("out", T.FLOAT, ["n", 7])], initializer=inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def test_quantize_int8_produces_a_qdq_graph_that_still_answers(tmp_path):
    from edgewatch.decision.laya_onnx import _onnx

    spec = replace(CLASSIFIERS["mini_xception"], outputs="probs")
    src = _float_graph(tmp_path / "float.onnx")
    faces = np.random.default_rng(1).integers(0, 256, (16, 48, 48), dtype=np.uint8)
    dst = quantize_int8(spec, src, tmp_path / "int8.onnx", faces)
    ops = {n.op_type for n in _onnx().load(str(dst)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops

    def classifier(name):
        return SpecClassifier(replace(spec, file=replace(spec.file, name=name, sha256=None, size=None)), tmp_path)

    crops = [np.repeat(f[..., None], 3, axis=2) for f in faces[:8]]
    a, b = classifier("float.onnx").predict(crops), classifier("int8.onnx").predict(crops)
    assert a.shape == b.shape == (8, 7)
    assert np.abs(a - b).max() < 0.1


def test_a_minus_infinity_pad_stays_float(tmp_path):
    from edgewatch.decision.laya_onnx import _onnx
    from edgewatch.emotion.quantize import _infinite_pads

    onnx = _onnx()
    h, T, nh = onnx.helper, onnx.TensorProto, onnx.numpy_helper
    inits = [nh.from_array(np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64), "pads"),
             nh.from_array(np.array(-np.inf, np.float32), "ninf"), nh.from_array(np.array(0, np.float32), "zero")]
    nodes = [h.make_node("Pad", ["x", "pads", "ninf"], ["a"], name="inf_pad"),
             h.make_node("Pad", ["a", "pads", "zero"], ["y"], name="zero_pad")]
    graph = h.make_graph(nodes, "pads", [h.make_tensor_value_info("x", T.FLOAT, [1, 1, 4, 4])],
                         [h.make_tensor_value_info("y", T.FLOAT, [1, 1, 8, 8])], initializer=inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "p.onnx"))
    assert _infinite_pads(tmp_path / "p.onnx") == ["inf_pad"]


def _stem_graph(path: Path, names: bool = True) -> Path:
    """A MobileNetV3-like stand-in: a stem conv, its HardSwish (HardSigmoid x Mul), a depthwise conv, then a 1x1 conv
    and a classifier, on the 3 x 112 x 112 input the mobilenetv3_small spec feeds."""
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T, nh = onnx.helper, onnx.TensorProto, onnx.numpy_helper
    rng = np.random.default_rng(0)
    inits = [nh.from_array(rng.normal(size=(4, 3, 3, 3)).astype(np.float32), "w_stem"),
             nh.from_array(rng.normal(size=(4, 1, 3, 3)).astype(np.float32), "w_dw"),
             nh.from_array(rng.normal(size=(8, 4, 1, 1)).astype(np.float32), "w_pw"),
             nh.from_array(np.abs(rng.normal(size=(8, 7))).astype(np.float32), "w_fc")]
    nodes = [h.make_node("Conv", ["x", "w_stem"], ["s"], name="stem", strides=[2, 2], pads=[1, 1, 1, 1]),
             h.make_node("HardSigmoid", ["s"], ["hs"], name="stem_hsig", alpha=1 / 6, beta=0.5),
             h.make_node("Mul", ["s", "hs"], ["a"], name="stem_hswish"),
             h.make_node("Conv", ["a", "w_dw"], ["d"], name="dw", group=4, pads=[1, 1, 1, 1]),
             h.make_node("Relu", ["d"], ["r"], name="relu"), h.make_node("Conv", ["r", "w_pw"], ["p"], name="pw"),
             h.make_node("GlobalAveragePool", ["p"], ["g"], name="gap"),
             h.make_node("Flatten", ["g"], ["f"], axis=1, name="flat"), h.make_node("MatMul", ["f", "w_fc"], ["out"], name="fc")]
    if not names:
        for n in nodes:
            n.name = ""
    graph = h.make_graph(nodes, "stem", [h.make_tensor_value_info("x", T.FLOAT, ["n", 3, 112, 112])],
                         [h.make_tensor_value_info("out", T.FLOAT, ["n", 7])], initializer=inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def test_the_stem_is_every_node_through_the_first_depthwise_conv(tmp_path):
    from edgewatch.emotion.quantize import _stem_nodes

    assert _stem_nodes(_stem_graph(tmp_path / "m.onnx")) == ["stem", "stem_hsig", "stem_hswish", "dw"]


def test_a_stem_without_a_depthwise_conv_or_node_names_is_refused(tmp_path):
    from edgewatch.emotion.quantize import _stem_nodes

    with pytest.raises(ValueError, match="depthwise"):
        _stem_nodes(_float_graph(tmp_path / "f.onnx"))
    with pytest.raises(ValueError, match="name"):
        _stem_nodes(_stem_graph(tmp_path / "unnamed.onnx", names=False))


def test_mobilenetv3_small_int8_keeps_its_stem_float_and_quantizes_the_rest(tmp_path):
    """MobileNetV3-Small's stem has one channel whose range swamps the int8 scale of the rest (docs/VISION_BENCH.md),
    so the int8 copy keeps the stem conv, its HardSwish and the first depthwise conv in float."""
    from edgewatch.decision.laya_onnx import _onnx

    faces = np.random.default_rng(1).integers(0, 256, (16, 48, 48), dtype=np.uint8)
    dst = quantize_int8(CLASSIFIERS["mobilenetv3_small"], _stem_graph(tmp_path / "float.onnx"), tmp_path / "int8.onnx",
                        faces)
    graph = _onnx().load(str(dst)).graph
    dequantized = {o for n in graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    assert [n.input[1] in dequantized for n in graph.node if n.op_type == "Conv"] == [False, False, True]


def test_an_unnamed_stem_is_named_before_it_is_kept_float(tmp_path):
    """quant_pre_process inlines MobileNetV3's HardSwish into a HardSigmoid and a Mul without names, so nodes are
    named before any is excluded by name."""
    from edgewatch.decision.laya_onnx import _onnx

    faces = np.random.default_rng(1).integers(0, 256, (16, 48, 48), dtype=np.uint8)
    src = _stem_graph(tmp_path / "float.onnx", names=False)
    graph = _onnx().load(str(quantize_int8(CLASSIFIERS["mobilenetv3_small"], src, tmp_path / "int8.onnx", faces))).graph
    dequantized = {o for n in graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    assert [n.input[1] in dequantized for n in graph.node if n.op_type == "Conv"] == [False, False, True]
    stem = [n for n in graph.node if n.op_type in ("HardSigmoid", "Mul")]
    assert len(stem) == 2 and not any(i in dequantized for n in stem for i in n.input)   # the HardSwish stays float


# ---------------------------------------------------------------- the fine-tuned float graph, checked before quantizing

MNV3, ENL0 = CLASSIFIERS["mobilenetv3_small"], CLASSIFIERS["efficientnet_lite0"]
BRIGHT, DARK = 135, 100   # through the catalog's normalisation 135 reads neutral and 100 angry; normalised twice, 135 reads angry


def _mean_graph(path: Path, size: int, bake=None) -> Path:
    """A stand-in for a fine-tuned graph: logits = mean(input) x [0..6], so a face brighter than the normalisation's
    mean answers the last class (neutral) and a darker one the first (angry). bake=(mean, std) puts that normalisation
    inside the graph as well, as the first export of scripts/train_fer_cnn.py did."""
    from edgewatch.decision.laya_onnx import _onnx

    onnx = _onnx()
    h, T, nh = onnx.helper, onnx.TensorProto, onnx.numpy_helper
    feat = 3 * size * size
    inits = [nh.from_array(np.ones((feat, 1), np.float32), "ones"),
             nh.from_array(np.arange(7, dtype=np.float32)[None, :] / feat, "w")]
    nodes, x = [], "x"
    if bake is not None:
        inits += [nh.from_array(np.asarray(bake[0], np.float32).reshape(1, 3, 1, 1), "mean"),
                  nh.from_array(np.asarray(bake[1], np.float32).reshape(1, 3, 1, 1), "std")]
        nodes += [h.make_node("Sub", ["x", "mean"], ["centred"]), h.make_node("Div", ["centred", "std"], ["normed"])]
        x = "normed"
    nodes += [h.make_node("Flatten", [x], ["f"], axis=1), h.make_node("MatMul", ["f", "ones"], ["s"]),
              h.make_node("MatMul", ["s", "w"], ["logits"])]
    graph = h.make_graph(nodes, "mean", [h.make_tensor_value_info("x", T.FLOAT, ["n", 3, size, size])],
                         [h.make_tensor_value_info("logits", T.FLOAT, ["n", 7])], initializer=inits)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


class _Recording(FerData):
    def rows(self, split):
        self.splits.append(split)
        return super().rows(split)


def _data(public: int = 10, extra_public: int = 4, private: int = 4) -> _Recording:
    """6 Training rows; the first `public` PublicTest faces alternate bright (labelled neutral) and dark (angry). The
    extra PublicTest rows and every PrivateTest row are bright faces labelled angry, so scoring them would show."""
    usage = np.array(["Training"] * 6 + ["PublicTest"] * (public + extra_public) + ["PrivateTest"] * private)
    pixels = np.full((len(usage), 48, 48), BRIGHT, np.uint8)
    labels = np.full(len(usage), EMOTIONS.index("angry"), np.int8)
    for i in range(public):
        bright = i % 2 == 0
        pixels[6 + i] = BRIGHT if bright else DARK
        labels[6 + i] = EMOTIONS.index("neutral" if bright else "angry")
    d = _Recording(pixels, labels, usage, np.zeros(len(usage), np.int8))
    d.splits = []
    return d


def _sidecar(src: Path, acc: float, rows: int | None, size: int = 112, arch: str = "mobilenetv3_small", **extra) -> None:
    side = {"arch": arch, "size_px": size, "best_publictest_acc": acc, **extra}
    if rows is not None:
        side["publictest_rows"] = rows
    src.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")


def _npz(tmp_path: Path, d: FerData) -> Path:
    p = tmp_path / "fer2013.npz"
    np.savez(p, pixels=d.pixels, fer_label=d.fer_label, usage=d.usage, ferplus_label=d.ferplus_label)
    return p


def test_float_check_passes_a_graph_fed_as_it_was_trained(tmp_path):
    from edgewatch.emotion.quantize import check_float

    src = _mean_graph(tmp_path / MNV3.file.name, 112)
    _sidecar(src, 1.0, 10)
    data = _data()
    r = check_float(MNV3, src, data)
    assert r["ok"] and r["rows"] == 10 and r["ort_accuracy"] == 1.0 and r["sidecar_accuracy"] == 1.0
    assert r["spec"] is MNV3 and data.splits == ["PublicTest"]   # the extra PublicTest rows and PrivateTest: never read


def test_float_check_refuses_a_graph_that_normalises_its_input_again(tmp_path):
    from edgewatch.emotion.quantize import check_float

    src = _mean_graph(tmp_path / MNV3.file.name, 112, bake=(MNV3.mean, MNV3.std))
    _sidecar(src, 1.0, 10)
    r = check_float(MNV3, src, _data())
    assert not r["ok"] and r["ort_accuracy"] == 0.5 and "not quantized" in r["message"]


@pytest.mark.parametrize("sidecar_acc,ok", [(0.995, True), (0.99, True), (0.985, False)])
def test_float_check_allows_one_point(tmp_path, sidecar_acc, ok):
    from edgewatch.emotion.quantize import check_float

    src = _mean_graph(tmp_path / MNV3.file.name, 112)
    _sidecar(src, sidecar_acc, 10)
    assert check_float(MNV3, src, _data())["ok"] is ok


def test_float_check_needs_a_sidecar_with_its_row_count(tmp_path):
    from edgewatch.emotion.quantize import check_float

    src = _mean_graph(tmp_path / MNV3.file.name, 112)
    r = check_float(MNV3, src, _data())
    assert not r["ok"] and "sidecar" in r["message"]
    _sidecar(src, 1.0, None)                                  # a sidecar from before the row count was recorded
    r = check_float(MNV3, src, _data())
    assert not r["ok"] and "publictest_rows" in r["message"]
    _sidecar(src, 1.0, 10, arch="efficientnet_lite0")         # another model's sidecar
    assert not check_float(MNV3, src, _data())["ok"]


def test_float_check_uses_a_smoke_models_own_size_and_refuses_a_full_one_of_another_size(tmp_path):
    from edgewatch.emotion.quantize import check_float

    src = _mean_graph(tmp_path / MNV3.file.name, 16)
    _sidecar(src, 1.0, 10, size=16, smoke=True)
    r = check_float(MNV3, src, _data())
    assert r["ok"] and r["spec"].size_px == 16
    _sidecar(src, 1.0, 10, size=16)
    r = check_float(MNV3, src, _data())
    assert not r["ok"] and "size_px" in r["message"]


def test_cli_check_only_runs_just_the_check(tmp_path, monkeypatch, capsys):
    from edgewatch.emotion import quantize

    models = tmp_path / "models"
    models.mkdir()
    _sidecar(_mean_graph(models / MNV3.file.name, 112), 1.0, 10)
    _sidecar(_mean_graph(models / ENL0.file.name, 112, bake=(ENL0.mean, ENL0.std)), 1.0, 10, arch="efficientnet_lite0")
    (models / CLASSIFIERS["mini_xception"].file.name).write_bytes(b"x")    # ported, not fine-tuned: nothing to check
    monkeypatch.setattr(quantize, "quantize_int8", lambda *a, **k: pytest.fail("quantized under --check-only"))
    code = quantize.main(["--data", str(_npz(tmp_path, _data())), "--models-dir", str(models), "--check-only"])
    out = capsys.readouterr().out
    assert code == 1
    assert any(line.startswith("mobilenetv3_small: ok") for line in out.splitlines())
    assert any(line.startswith("efficientnet_lite0: REFUSED") for line in out.splitlines())


def test_cli_quantizes_checked_models_and_continues_past_a_failure(tmp_path, monkeypatch, capsys):
    from edgewatch.emotion import quantize

    models = tmp_path / "models"
    models.mkdir()
    (models / CLASSIFIERS["mini_xception"].file.name).write_bytes(b"x")
    _sidecar(_mean_graph(models / MNV3.file.name, 112), 1.0, 10)
    _sidecar(_mean_graph(models / ENL0.file.name, 112, bake=(ENL0.mean, ENL0.std)), 1.0, 10, arch="efficientnet_lite0")
    calls = []

    def fake(spec, src, dst, faces):
        calls.append((spec.key, len(faces)))
        if spec.key == "mini_xception":
            raise RuntimeError("calibration broke")
        Path(dst).write_bytes(b"int8")
        return dst

    monkeypatch.setattr(quantize, "quantize_int8", fake)
    code = quantize.main(["--data", str(_npz(tmp_path, _data())), "--models-dir", str(models), "--n", "4"])
    out = capsys.readouterr().out
    assert code == 1 and calls == [("mini_xception", 4), ("mobilenetv3_small", 4)]   # the refused graph is never quantized
    assert "mini_xception_int8: failed: RuntimeError: calibration broke" in out
    assert (models / CLASSIFIERS["mobilenetv3_small_int8"].file.name).exists()
    assert not (models / CLASSIFIERS["efficientnet_lite0_int8"].file.name).exists()


def test_training_script_normalises_as_the_catalog_specs_say():
    """scripts/train_fer_cnn.py trains with this normalisation and exports the bare backbone, so the catalog spec's
    mean/std must be the same numbers (the script imports torch only inside its functions)."""
    spec = importlib.util.spec_from_file_location("train_fer_cnn", ROOT / "scripts" / "train_fer_cnn.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for arch in script.ARCHS:
        assert script.NORM[arch] == (CLASSIFIERS[arch].mean, CLASSIFIERS[arch].std), arch
        assert CLASSIFIERS[arch].scale == 1 / 255 and CLASSIFIERS[arch].colour == "grey3"


def input_readers(path: Path) -> list[str]:
    """The ops that read an ONNX graph's input."""
    from edgewatch.decision.laya_onnx import _onnx

    g = _onnx().load(str(path), load_external_data=False).graph
    return [n.op_type for n in g.node if g.input[0].name in n.input]


@pytest.mark.parametrize("key", ["mobilenetv3_small", "efficientnet_lite0"])
def test_fine_tuned_graphs_take_the_normalised_input_straight_into_a_conv(key):
    path = ROOT / "models" / "emotion" / CLASSIFIERS[key].file.name
    if not path.exists():
        pytest.skip(f"{key} not trained yet")
    readers = input_readers(path)
    # no Sub/Div normalisation inside the graph: the input goes straight into the first convolution (EfficientNet-Lite0's
    # TensorFlow "same" padding reads the input's shape and pads it first)
    assert readers and set(readers) <= {"Conv", "Pad", "Shape"}, readers
