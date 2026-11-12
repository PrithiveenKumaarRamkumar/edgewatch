"""Quantize MobileNetV3-Small with its stem (features.0) and the depthwise conv that reads the stem's output kept
float; score on PublicTest[:1000] against fp32 and the as-built int8."""
import sys, tempfile
from pathlib import Path
import numpy as np
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from edgewatch import winrt
winrt.ensure_msvc_runtime()
import onnx, onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from edgewatch.bench.vision_data import load_fer
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.onnx_classifier import preprocess_spec
from edgewatch.emotion.quantize import calibration_faces
spec = CLASSIFIERS["mobilenetv3_small"]
src = repo / "models" / "emotion" / spec.file.name
data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
rows = data.rows("PublicTest")[:1000]
xv = preprocess_spec(spec, [np.repeat(p[..., None], 3, axis=2) for p in data.pixels[rows]]); yv = data.fer_label[rows]
xc = preprocess_spec(spec, [np.repeat(f[..., None], 3, axis=2) for f in calibration_faces(data, 200)])
def acc(p):
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    o = np.concatenate([s.run(None, {n: xv[i:i + 50]})[0] for i in range(0, len(xv), 50)])
    return float((o.argmax(1) == yv).mean())
with tempfile.TemporaryDirectory() as tmp:
    pre = Path(tmp) / "pre.onnx"
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    g = onnx.load(str(pre)).graph
    stem_end = next(i for i, n in enumerate(g.node) if n.output[0] == "/features/features.1/block/block.0/block.0.0/Conv_output_0")
    exclude = [n.name for n in g.node[:stem_end + 1]]
    print("kept float:", len(exclude), "nodes:", sorted({n.op_type for n in g.node[:stem_end + 1]}))
    name = g.input[0].name
    class R(CalibrationDataReader):
        def __init__(self): self.it = iter(xc)
        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {name: x[None]}
    dst = out / "mobilenetv3_small_stem_float.onnx"
    quantize_static(str(pre), str(dst), R(), quant_format=QuantFormat.QDQ, per_channel=True, nodes_to_exclude=exclude)
print(f"fp32 {acc(src):.4f}; as-built int8 {acc(repo / 'models' / 'emotion' / 'mobilenetv3_small_fer2013_int8.onnx'):.4f}; "
      f"stem kept float {acc(dst):.4f}")
