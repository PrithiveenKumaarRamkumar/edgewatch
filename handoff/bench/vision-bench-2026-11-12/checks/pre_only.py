"""Score the float graph after onnxruntime's quant_pre_process alone (no quantization), on PublicTest[:1000]."""
import sys
from pathlib import Path
import numpy as np
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from edgewatch import winrt
winrt.ensure_msvc_runtime()
import onnx
import onnxruntime as ort
from onnxruntime.quantization.shape_inference import quant_pre_process
from edgewatch.bench.vision_data import load_fer
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.onnx_classifier import preprocess_spec
data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
rows = data.rows("PublicTest")[:1000]
for key in sys.argv[3:]:
    spec = CLASSIFIERS[key]
    src = repo / "models" / "emotion" / spec.file.name
    xv = preprocess_spec(spec, [np.repeat(p[..., None], 3, axis=2) for p in data.pixels[rows]])
    yv = data.fer_label[rows].astype(np.int64)
    pre = out / f"{key}_pre.onnx"
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    for label, path in (("fp32", src), ("pre_process only", pre)):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        o = np.concatenate([s.run(None, {name: xv[i:i + 50]})[0] for i in range(0, len(xv), 50)])
        print(f"{key:18s} {label:17s} accuracy {(o.argmax(1) == yv).mean():.4f}; input {s.get_inputs()[0].shape}; "
              f"ops {len(onnx.load(str(path)).graph.node)}", flush=True)
