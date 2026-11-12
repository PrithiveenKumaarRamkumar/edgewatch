"""Port oarriaga's Mini-Xception (face_classification's fer2013_mini_XCEPTION.102-0.66.hdf5: Keras 2.0.5,
FER2013, 7 classes) to ONNX for the vision benchmark's C3, and check the export against edgewatch's independent
NumPy forward pass (edgewatch.emotion.mini_xception).

Runs in .venv-torch (torch, h5py, onnx, onnxruntime: scripts/requirements-torch.txt), from the repo root. It puts
this checkout's src/ on sys.path itself, so PYTHONPATH=src is optional:
    tpy scripts/port_mini_xception.py --hdf5 models/emotion/fer2013_mini_XCEPTION.102-0.66.hdf5 --out models/emotion/mini_xception.onnx

It verifies the HDF5 against the catalog's pinned size and sha256 (a mismatch deletes the file and stops, as the
catalog does with any download; `python -m edgewatch emotion install --catalog` fetches it again), prints the
HDF5's layers, and stops (exit 2) before porting if they differ from mini_XCEPTION (mini_xception.check_config).
Then it writes:
- the ONNX graph: input `input` (n, 1, 64, 64) float32 in [-1, 1] (x / 255, minus 0.5, over 0.5), output `probs`
  (n, 7), softmax probabilities in EMOTIONS order; opset 17, ir_version 10;
- <out stem>.weights.npz beside it: the Keras weights as "<layer>/<param>", each BN's "<layer>/epsilon" from its
  config, and "layers.json", the HDF5's layer names in its order (a JSON string);
and prints `max|dp| <value> over 64 inputs` (ONNX Runtime against the NumPy reference; exit 1 above 1e-4) and the
parameter count.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOLERANCE = 1e-4
N_CHECK = 64
_SHOWN = ("batch_input_shape", "filters", "kernel_size", "pool_size", "strides", "padding", "use_bias", "epsilon",
          "activation")


def _text(v) -> str:
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def read_hdf5(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """The HDF5's model_config, parsed, and its weights as {"<layer>/<param>": float32 array}."""
    import h5py

    with h5py.File(path, "r") as f:
        config = json.loads(_text(f.attrs["model_config"]))
        g = f["model_weights"] if "model_weights" in f else f
        weights = {}
        for layer in map(_text, g.attrs["layer_names"]):
            for wn in map(_text, g[layer].attrs["weight_names"]):  # e.g. "conv2d_1_1/kernel:0"
                weights[f"{layer}/{wn.split('/')[-1].split(':')[0]}"] = np.asarray(g[layer][wn], np.float32)
    return config, weights


def describe(layer: dict) -> str:
    """One HDF5 layer: its class, name, the config values the port depends on, and the layers it reads."""
    c = layer["config"]
    shown = ", ".join(f"{k} {'x'.join(map(str, c[k])) if k in ('kernel_size', 'pool_size', 'strides') else c[k]}"
                      for k in _SHOWN if k in c)
    inbound = ", ".join(n[0] for node in layer.get("inbound_nodes", []) for n in node)
    return f"{layer['class_name']:<22} {layer['name']:<26} {shown}" + (f"  <- {inbound}" if inbound else "")


def torch_model(weights: dict[str, np.ndarray]):
    """mini_XCEPTION in PyTorch (NCHW), written out by hand, holding the HDF5's weights. Keras's HWIO kernels
    become OIHW; a SeparableConv2D becomes a depthwise conv (groups=in) then a 1x1 conv; each BN keeps its config's
    epsilon; "same" max-pooling pads with -inf first. Each class's layer names are taken in creation order
    (architecture()'s, which Keras numbered by), not the HDF5's depth-sorted order (BNs 1, 2, 4, 5, 3, ...)."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from edgewatch.emotion.mini_xception import FILTERS, SIZE, architecture

    names: dict[str, list[str]] = {}
    for L in architecture():
        names.setdefault(L["class_name"], []).append(L["name"])
    take = {cls: iter(v) for cls, v in names.items()}
    unused = {k for k in weights if not k.endswith("/epsilon")}

    def tensor(key, axes=None):
        unused.remove(key)
        a = weights[key] if axes is None else weights[key].transpose(axes)
        return torch.from_numpy(np.ascontiguousarray(a, np.float32))

    def param(key, axes=None):
        return nn.Parameter(tensor(key, axes), requires_grad=False)

    def conv(stride=1, padding=0):
        name = next(take["Conv2D"])
        kh, kw, cin, cout = weights[f"{name}/kernel"].shape
        bias = f"{name}/bias" in weights
        c = nn.Conv2d(cin, cout, (kh, kw), stride, padding, bias=bias)
        c.weight = param(f"{name}/kernel", (3, 2, 0, 1))  # HWIO -> OIHW
        if bias:
            c.bias = param(f"{name}/bias")
        return c

    def sep():
        name = next(take["SeparableConv2D"])
        cin, cout = weights[f"{name}/depthwise_kernel"].shape[2], weights[f"{name}/pointwise_kernel"].shape[3]
        depthwise = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)  # "same" 3x3/1: one each side
        depthwise.weight = param(f"{name}/depthwise_kernel", (2, 3, 0, 1))     # (h, w, in, 1) -> (in, 1, h, w)
        pointwise = nn.Conv2d(cin, cout, 1, bias=False)
        pointwise.weight = param(f"{name}/pointwise_kernel", (3, 2, 0, 1))     # (1, 1, in, out) -> (out, in, 1, 1)
        return nn.Sequential(depthwise, pointwise)

    def bn():
        name = next(take["BatchNormalization"])
        b = nn.BatchNorm2d(weights[f"{name}/gamma"].size, eps=float(weights[f"{name}/epsilon"]))
        b.weight, b.bias = param(f"{name}/gamma"), param(f"{name}/beta")
        b.running_mean, b.running_var = tensor(f"{name}/moving_mean"), tensor(f"{name}/moving_variance")
        return b

    class MiniXception(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Sequential(conv(), bn(), nn.ReLU(), conv(), bn(), nn.ReLU())  # "valid": no padding
            self.residual, self.main, self.pool_pads = nn.ModuleList(), nn.ModuleList(), []
            size = SIZE - 4
            for _ in FILTERS:  # Keras created each module's residual branch first
                self.residual.append(nn.Sequential(conv(stride=2), bn()))  # 1x1/2 "same" never pads
                self.main.append(nn.Sequential(sep(), bn(), nn.ReLU(), sep(), bn()))
                # TensorFlow's "same" for 3x3/2: one pixel after on an even side, one each side on an odd one
                before = size % 2
                self.pool_pads.append((before, 1, before, 1))  # F.pad's order: left, right, top, bottom
                size = (size + 1) // 2
            self.head = conv(padding=1)

        def forward(self, x):
            x = self.base(x)
            for residual, main, pads in zip(self.residual, self.main, self.pool_pads):
                x = F.max_pool2d(F.pad(main(x), pads, value=float("-inf")), 3, 2) + residual(x)
            return F.softmax(self.head(x).mean(dim=(2, 3)), dim=1)

    model = MiniXception().eval()
    if unused:
        raise ValueError(f"HDF5 weights the port did not place: {sorted(unused)}")
    return model


def export(model, out: Path) -> None:
    """The model as ONNX at `out`: opset 17, a dynamic batch, ir_version 10."""
    import onnx  # after winrt.ensure_msvc_runtime(), which main() calls first
    import torch

    from edgewatch.emotion.mini_xception import SIZE

    with torch.no_grad():
        torch.onnx.export(model, (torch.zeros(1, 1, SIZE, SIZE),), str(out), input_names=["input"],
                          output_names=["probs"], dynamic_axes={"input": {0: "n"}, "probs": {0: "n"}},
                          opset_version=17, dynamo=False)
    m = onnx.load(str(out))
    m.ir_version = 10  # what onnxruntime 1.31 reads (onnx 1.23 writes 14)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))


def parity(onnx_path: Path, weights: dict[str, np.ndarray]) -> float:
    """max |ONNX Runtime - NumPy reference| over N_CHECK random inputs in [-1, 1]."""
    from edgewatch import winrt
    from edgewatch.emotion.mini_xception import SIZE, forward

    ort = winrt.import_onnxruntime()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(-1, 1, (N_CHECK, SIZE, SIZE, 1)).astype(np.float32)
    got = sess.run(["probs"], {"input": np.ascontiguousarray(x.transpose(0, 3, 1, 2))})[0]
    return float(np.abs(got - forward(weights, x)).max())


def main(argv: list[str] | None = None) -> int:
    from edgewatch import winrt
    from edgewatch.emotion.catalog import SOURCES, verify
    from edgewatch.emotion.mini_xception import check_config

    source = SOURCES["mini_xception_hdf5"]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hdf5", type=Path, default=ROOT / "models" / "emotion" / source.name)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "emotion" / "mini_xception.onnx")
    args = ap.parse_args(argv)
    winrt.ensure_msvc_runtime(ROOT / "models" / "runtime")  # before onnx and onnxruntime load (old VC++ runtimes)

    verify(args.hdf5, source)  # a truncated or changed download is deleted and refused
    config, weights = read_hdf5(args.hdf5)
    layers = config["config"]["layers"]
    print(f"{args.hdf5}: {len(layers)} layers, {len(weights)} weight arrays")
    for L in layers:
        print("  " + describe(L))
    problems = check_config(config)
    if problems:
        print("The HDF5 is not mini_XCEPTION, so it was not ported:", *problems, sep="\n  ")
        return 2

    total = sum(a.size for a in weights.values())
    moving = sum(a.size for k, a in weights.items() if k.split("/")[1].startswith("moving_"))
    for L in layers:
        if L["class_name"] == "BatchNormalization":
            weights[f"{L['name']}/epsilon"] = np.asarray(L["config"]["epsilon"])
    npz = args.out.with_name(args.out.stem + ".weights.npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz, **weights, **{"layers.json": np.asarray(json.dumps([L["name"] for L in layers]))})
    export(torch_model(weights), args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes) and {npz.name} ({npz.stat().st_size:,} bytes)")

    dp = parity(args.out, weights)
    print(f"max|dp| {dp:.2e} over {N_CHECK} inputs")
    print(f"parameters {total:,} ({total - moving:,} trainable, {moving:,} BN moving statistics)")
    if dp > TOLERANCE:
        print(f"ONNX and the NumPy reference differ by more than {TOLERANCE:g}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
