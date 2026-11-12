"""Mini-Xception (oarriaga/face_classification's `mini_XCEPTION`: Keras 2.0.5 on TensorFlow, trained on
FER2013) as a NumPy forward pass: the independent reference that scripts/port_mini_xception.py checks its ONNX
export against. NumPy only (no Keras, TensorFlow or torch), so it imports in edgewatch's venv and in .venv-torch.

The layers follow Keras/TensorFlow, where they differ from PyTorch's defaults:
- Conv2D is a cross-correlation with an HWIO kernel. "valid" pads nothing (the first two convs); "same" pads by
  TensorFlow's rule (`same_pads`).
- BatchNormalization is gamma * (x - moving_mean) / sqrt(moving_variance + epsilon) + beta, with the layer's own
  epsilon (Keras's default 1e-3, not PyTorch's 1e-5).
- SeparableConv2D is a depthwise conv ((h, w, in, 1) kernel) then a pointwise one ((1, 1, in, out)), with no
  bias and nothing in between.
- MaxPooling2D 3x3/2 "same" pads with -inf by TensorFlow's rule: only the bottom and right of an even side
  (PyTorch's symmetric padding=1 would be off by one pixel there), one pixel each side of an odd one (the
  third module pools 15 -> 8).

Weights are keyed "<keras layer>/<param>" (conv2d_1/kernel, separable_conv2d_1/depthwise_kernel,
batch_normalization_1/moving_variance, ...), plus a "<bn layer>/epsilon" scalar per BN, as the port writes them to
models/emotion/mini_xception.weights.npz.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

SIZE = 64                    # input: 64x64 grey, x / 255 then (x - 0.5) / 0.5, so [-1, 1]
FILTERS = (16, 32, 64, 128)  # the four residual modules
CLASSES = 7                  # FER2013's: angry, disgust, fear, happy, sad, surprise, neutral


def architecture() -> list[dict]:
    """oarriaga's mini_XCEPTION((64, 64, 1), num_classes=7) as Keras 2.0.5 builds it, one dict per layer in
    creation order: class_name; name (Keras's default, each class numbered in creation order, so a module's
    residual BN comes before its main-branch BNs); the config values inference depends on; and inbound, the
    layers it reads. scripts/port_mini_xception.py stops when the HDF5 differs from this (check_config)."""
    layers: list[dict] = []
    count: dict[str, int] = {}

    def add(cls, prefix, config, *inbound, name=None):
        if name is None:
            count[prefix] = count.get(prefix, 0) + 1
            name = f"{prefix}_{count[prefix]}"
        layers.append({"class_name": cls, "name": name, "config": config, "inbound": list(inbound)})
        return name

    def conv(x, filters, k, stride, padding, bias=False):
        return add("Conv2D", "conv2d", {"filters": filters, "kernel_size": [k, k], "strides": [stride, stride],
                                        "padding": padding, "use_bias": bias, "activation": "linear",
                                        "dilation_rate": [1, 1], "data_format": "channels_last"}, x)

    def sep(x, filters):
        return add("SeparableConv2D", "separable_conv2d", {
            "filters": filters, "kernel_size": [3, 3], "strides": [1, 1], "padding": "same", "use_bias": False,
            "depth_multiplier": 1, "activation": "linear", "dilation_rate": [1, 1], "data_format": "channels_last"}, x)

    def bn(x):
        return add("BatchNormalization", "batch_normalization", {"axis": -1, "center": True, "scale": True}, x)

    def act(x, fn, name=None):
        return add("Activation", "activation", {"activation": fn}, x, name=name)

    x = add("InputLayer", "input", {"batch_input_shape": [None, SIZE, SIZE, 1]})
    for _ in range(2):                                     # base
        x = act(bn(conv(x, 8, 3, 1, "valid")), "relu")
    for f in FILTERS:                                      # modules
        residual = bn(conv(x, f, 1, 2, "same"))
        y = bn(sep(act(bn(sep(x, f)), "relu"), f))
        y = add("MaxPooling2D", "max_pooling2d",
                {"pool_size": [3, 3], "strides": [2, 2], "padding": "same", "data_format": "channels_last"}, y)
        x = add("Add", "add", {}, y, residual)
    x = conv(x, CLASSES, 3, 1, "same", bias=True)          # head
    x = add("GlobalAveragePooling2D", "global_average_pooling2d", {"data_format": "channels_last"}, x)
    act(x, "softmax", name="predictions")
    return layers


def check_config(model_config: dict) -> list[str]:
    """How a Keras model_config (the HDF5's root attribute, parsed) differs from architecture(): one line per
    difference, "<layer>: ...", and none when it is mini_XCEPTION. Compares each layer's class, inbound layers
    and the config values architecture() lists; other keys (initialisers, regularisers) do not change inference."""
    found = {L["name"]: L for L in model_config["config"]["layers"]}
    want = architecture()
    known = {w["name"] for w in want}
    out = [f"{name}: not in mini_XCEPTION" for name in found if name not in known]
    for w in want:
        name, f = w["name"], found.get(w["name"])
        if f is None:
            out.append(f"{name}: missing")
            continue
        if f["class_name"] != w["class_name"]:
            out.append(f"{name}: {f['class_name']}, expected {w['class_name']}")
        out += [f"{name}: {k} {f['config'].get(k)!r}, expected {v!r}"
                for k, v in w["config"].items() if f["config"].get(k) != v]
        inbound = [n[0] for node in f.get("inbound_nodes", []) for n in node]
        if inbound != w["inbound"]:
            out.append(f"{name}: reads {inbound}, expected {w['inbound']}")
    return out


def same_pads(n: int, k: int, stride: int) -> tuple[int, int]:
    """TensorFlow's "same" padding of an n-pixel side for a k-wide window at `stride`: (before, after), with any
    odd pixel after."""
    total = max((-(-n // stride) - 1) * stride + k - n, 0)
    return total // 2, total - total // 2


def _pad(x: np.ndarray, k: int, stride: int, padding: str, value: float = 0.0) -> np.ndarray:
    if padding == "valid":
        return x
    return np.pad(x, ((0, 0), same_pads(x.shape[1], k, stride), same_pads(x.shape[2], k, stride), (0, 0)),
                  constant_values=value)


def _taps(x: np.ndarray, k: int, stride: int):
    """For each tap (i, j) of a k x k window: (i, j, x[:, a*stride + i, b*stride + j, :] over every output (a, b))."""
    oh, ow = (x.shape[1] - k) // stride + 1, (x.shape[2] - k) // stride + 1
    for i in range(k):
        for j in range(k):
            yield i, j, x[:, i:i + stride * (oh - 1) + 1:stride, j:j + stride * (ow - 1) + 1:stride]


def conv2d(x: np.ndarray, kernel: np.ndarray, stride: int = 1, padding: str = "valid") -> np.ndarray:
    """Keras Conv2D without its bias: (n, h, w, c) and an HWIO kernel (k, k, c, out) -> (n, oh, ow, out)."""
    k = kernel.shape[0]
    return sum(t @ kernel[i, j] for i, j, t in _taps(_pad(x, k, stride, padding), k, stride))


def separable_conv2d(x: np.ndarray, depthwise: np.ndarray, pointwise: np.ndarray, padding: str = "same") -> np.ndarray:
    """Keras SeparableConv2D at stride 1, depth multiplier 1, no bias: depthwise (k, k, c, 1), then pointwise
    (1, 1, c, out)."""
    k = depthwise.shape[0]
    d = sum(t * depthwise[i, j, :, 0] for i, j, t in _taps(_pad(x, k, 1, padding), k, 1))
    return d @ pointwise[0, 0]


def maxpool_same_3x3_s2(x: np.ndarray) -> np.ndarray:
    """Keras MaxPooling2D((3, 3), strides=(2, 2), padding="same"): (n, h, w, c) -> (n, ceil(h/2), ceil(w/2), c).
    Pads with -inf by TensorFlow's rule: the bottom and right only on an even side, one each side on an odd one."""
    return reduce(np.maximum, (t for _, _, t in _taps(_pad(x, 3, 2, "same", -np.inf), 3, 2)))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(weights, x: np.ndarray) -> np.ndarray:
    """(n, 64, 64, 1) float32 in [-1, 1] -> (n, 7) probabilities in float64, layer by layer through
    architecture(). `weights` maps "<layer>/<param>" to arrays (the port's .npz loads as one); other keys are
    ignored."""
    layers = architecture()
    last = {n: i for i, L in enumerate(layers) for n in L["inbound"]}  # where each output is read for the last time
    out: dict[str, np.ndarray] = {}
    for i, L in enumerate(layers):
        kind, name, cfg = L["class_name"], L["name"], L["config"]
        ins = [out[n] for n in L["inbound"]]

        def p(param: str, name: str = name) -> np.ndarray:
            return np.asarray(weights[f"{name}/{param}"], np.float64)

        if kind == "InputLayer":
            y = np.asarray(x, np.float64)
        elif kind == "Conv2D":
            y = conv2d(ins[0], p("kernel"), cfg["strides"][0], cfg["padding"])
            if cfg["use_bias"]:
                y = y + p("bias")
        elif kind == "SeparableConv2D":
            y = separable_conv2d(ins[0], p("depthwise_kernel"), p("pointwise_kernel"), cfg["padding"])
        elif kind == "BatchNormalization":
            y = p("gamma") * (ins[0] - p("moving_mean")) / np.sqrt(p("moving_variance") + p("epsilon")) + p("beta")
        elif kind == "Activation":
            y = np.maximum(ins[0], 0.0) if cfg["activation"] == "relu" else _softmax(ins[0])
        elif kind == "MaxPooling2D":
            y = maxpool_same_3x3_s2(ins[0])
        elif kind == "Add":
            y = ins[0] + ins[1]
        elif kind == "GlobalAveragePooling2D":
            y = ins[0].mean(axis=(1, 2))
        else:
            raise ValueError(f"{name}: no NumPy version of {kind}")
        out[name] = y
        for n in L["inbound"]:
            if last[n] == i:
                del out[n]
    return out[layers[-1]["name"]]
