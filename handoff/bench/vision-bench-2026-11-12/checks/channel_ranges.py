"""Per-channel ranges of chosen activations in a float graph over a few faces: a per-tensor int8 scale is set by
the widest channel, so a wide spread between channels starves the narrow ones."""
import sys
from pathlib import Path
import numpy as np
repo = Path(sys.argv[1]); fp = sys.argv[2]; key = sys.argv[3]; tensors = sys.argv[4:]
sys.path.insert(0, str(repo / "src"))
from edgewatch import winrt
winrt.ensure_msvc_runtime()
import onnx, onnxruntime as ort
from edgewatch.bench.vision_data import load_fer
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.onnx_classifier import preprocess_spec
m = onnx.load(fp)
have = {o for n in m.graph.node for o in n.output}
for t in tensors:
    assert t in have, t
    m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
x = preprocess_spec(CLASSIFIERS[key], [np.repeat(p[..., None], 3, axis=2) for p in data.pixels[data.rows("Training")[:64]]])
outs = s.run(tensors, {s.get_inputs()[0].name: x})
for t, o in zip(tensors, outs):
    ch = np.abs(o).max(axis=(0, 2, 3)) if o.ndim == 4 else np.abs(o).max(axis=0)
    ch = np.sort(ch)[::-1]
    print(f"{t}: {len(ch)} channels; max|x| by channel: top {np.round(ch[:4], 2).tolist()} ... median {np.median(ch):.3f} "
          f"... min {ch[-1]:.4f}; per-tensor int8 step {2 * ch[0] / 255:.3f}; channels whose range is under 2 steps: "
          f"{int((ch < 2 * 2 * ch[0] / 255).sum())}")
