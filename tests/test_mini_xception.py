"""Mini-Xception's NumPy reference (edgewatch.emotion.mini_xception), which the ONNX port is checked against:
Keras's "same" max-pooling, a forward pass on random weights, the architecture gate the port runs first, and,
once `tpy scripts/port_mini_xception.py` has run, the ONNX graph against the reference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgewatch.emotion.mini_xception import architecture, check_config, forward, maxpool_same_3x3_s2

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "emotion"


def random_weights(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random weights of mini_XCEPTION's shapes, keyed as the port writes them: Keras's default layer names,
    each class numbered in creation order (a module's residual conv and BN are created before its main branch).
    Kernels have std sqrt(1 / fan_in): He's sqrt(2 / fan_in) grows the logits to ~600 and saturates the softmax."""
    w: dict[str, np.ndarray] = {}

    def conv(name, kh, kw, cin, cout):
        w[f"{name}/kernel"] = rng.normal(0, np.sqrt(1 / (kh * kw * cin)), (kh, kw, cin, cout)).astype(np.float32)

    def sep(name, cin, cout):
        w[f"{name}/depthwise_kernel"] = rng.normal(0, np.sqrt(1 / 9), (3, 3, cin, 1)).astype(np.float32)
        w[f"{name}/pointwise_kernel"] = rng.normal(0, np.sqrt(1 / cin), (1, 1, cin, cout)).astype(np.float32)

    def bn(name, c):
        w[f"{name}/gamma"] = rng.uniform(0.5, 1.5, c).astype(np.float32)
        w[f"{name}/beta"] = rng.normal(0, 0.1, c).astype(np.float32)
        w[f"{name}/moving_mean"] = rng.normal(0, 0.1, c).astype(np.float32)
        w[f"{name}/moving_variance"] = rng.uniform(0.5, 1.5, c).astype(np.float32)
        w[f"{name}/epsilon"] = np.asarray(1e-3)

    conv("conv2d_1", 3, 3, 1, 8)
    bn("batch_normalization_1", 8)
    conv("conv2d_2", 3, 3, 8, 8)
    bn("batch_normalization_2", 8)
    cin = 8
    for m, f in enumerate((16, 32, 64, 128)):
        conv(f"conv2d_{3 + m}", 1, 1, cin, f)
        bn(f"batch_normalization_{3 + 3 * m}", f)
        sep(f"separable_conv2d_{1 + 2 * m}", cin, f)
        bn(f"batch_normalization_{4 + 3 * m}", f)
        sep(f"separable_conv2d_{2 + 2 * m}", f, f)
        bn(f"batch_normalization_{5 + 3 * m}", f)
        cin = f
    conv("conv2d_7", 3, 3, 128, 7)
    w["conv2d_7/bias"] = rng.normal(0, 0.1, 7).astype(np.float32)
    return w


def keras_config(layers: list[dict]) -> dict:
    """Layers in architecture()'s form, written as the Keras 2 model_config an HDF5 stores (with config keys
    that do not change inference, which the check ignores)."""
    return {"class_name": "Model", "config": {"name": "model_1", "layers": [
        {"class_name": L["class_name"], "name": L["name"], "config": {"name": L["name"], "trainable": True, **L["config"]},
         "inbound_nodes": [[[n, 0, 0, {}] for n in L["inbound"]]] if L["inbound"] else []}
        for L in layers]}}


def test_maxpool_same_pads_only_bottom_and_right():
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1)
    assert maxpool_same_3x3_s2(x)[0, :, :, 0].tolist() == [[10, 11], [14, 15]]   # symmetric padding would give [[5,7],[13,15]]


def test_maxpool_same_on_an_odd_side_pads_both_sides_with_minus_inf():
    # TensorFlow's "same" rule pads an odd side one pixel before and one after (the third module pools 15 -> 8).
    # Padding only the bottom/right would give [[-1,-3,-5],...]; padding with 0 would put 0 in every border window.
    x = -np.arange(1, 26, dtype=np.float32).reshape(1, 5, 5, 1)
    assert maxpool_same_3x3_s2(x)[0, :, :, 0].tolist() == [[-1, -2, -4], [-6, -7, -9], [-16, -17, -19]]


def test_forward_on_tiny_random_weights_returns_probabilities():
    rng = np.random.default_rng(0)
    p = forward(random_weights(rng), rng.uniform(-1, 1, (2, 64, 64, 1)).astype(np.float32))
    assert p.shape == (2, 7) and np.isfinite(p).all() and (p >= 0).all()
    assert np.allclose(p.sum(axis=1), 1.0)
    assert not np.allclose(p[0], p[1])  # each row answers its own input


def test_architecture_check_names_each_layer_that_differs():
    assert check_config(keras_config(architecture())) == []
    changed = architecture()
    by_name = {L["name"]: L for L in changed}
    by_name["conv2d_1"]["config"]["padding"] = "same"             # mini_XCEPTION's base convs are "valid"
    by_name["add_1"]["inbound"] = ["max_pooling2d_1", "conv2d_3"]  # the residual without its BN
    problems = check_config(keras_config(changed[:-1]))             # and no softmax layer
    assert sorted(p.split(":")[0] for p in problems) == ["add_1", "conv2d_1", "predictions"]


@pytest.mark.skipif(not (MODELS / "mini_xception.onnx").exists() or not (MODELS / "mini_xception.weights.npz").exists(),
                    reason="Mini-Xception not ported (tpy scripts/port_mini_xception.py)")
def test_ported_onnx_matches_numpy():
    from edgewatch import winrt

    ort = winrt.import_onnxruntime()
    sess = ort.InferenceSession(str(MODELS / "mini_xception.onnx"), providers=["CPUExecutionProvider"])
    with np.load(MODELS / "mini_xception.weights.npz") as f:
        weights = dict(f)
    x = np.random.default_rng(1).uniform(-1, 1, (16, 64, 64, 1)).astype(np.float32)
    got = sess.run(["probs"], {"input": np.ascontiguousarray(x.transpose(0, 3, 1, 2))})[0]
    assert got.shape == (16, 7)
    assert np.abs(got - forward(weights, x)).max() <= 1e-4
