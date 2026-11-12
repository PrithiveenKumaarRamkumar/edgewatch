"""Why does MobileNetV3-Small's static int8 copy collapse? Build int8 variants of a fine-tuned float graph into the
scratchpad and score each on 1,000 PublicTest rows (never PrivateTest), through the catalog spec's preprocessing.

usage: python int8_variants.py REPO OUT_DIR KEY [variant ...]
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

repo, out_dir, key = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
wanted = sys.argv[4:]
sys.path.insert(0, str(repo / "src"))
from edgewatch import winrt  # noqa: E402

winrt.ensure_msvc_runtime()
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,  # noqa: E402
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402

from edgewatch.bench.vision_data import load_fer  # noqa: E402
from edgewatch.emotion.catalog import CLASSIFIERS  # noqa: E402
from edgewatch.emotion.onnx_classifier import preprocess_spec  # noqa: E402
from edgewatch.emotion.quantize import _infinite_pads, calibration_faces  # noqa: E402

spec = CLASSIFIERS[key]
src = repo / "models" / "emotion" / spec.file.name
data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
rows = data.rows("PublicTest")[:1000]
xv = preprocess_spec(spec, [np.repeat(p[..., None], 3, axis=2) for p in data.pixels[rows]])
yv = data.fer_label[rows].astype(np.int64)


def accuracy(path: Path) -> float:
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    out = np.concatenate([s.run(None, {name: xv[i:i + 50]})[0] for i in range(0, len(xv), 50)])
    return float((out.argmax(1) == yv).mean())


def build(dst: Path, n=200, method=CalibrationMethod.MinMax, op_types=None, extra=None, per_channel=True):
    faces = calibration_faces(data, n)
    x = preprocess_spec(spec, [np.repeat(f[..., None], 3, axis=2) for f in faces])
    name = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(x)

        def get_next(self):
            xi = next(self.it, None)
            return None if xi is None else {name: xi[None]}

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
        kw = dict(quant_format=QuantFormat.QDQ, per_channel=per_channel, nodes_to_exclude=_infinite_pads(pre),
                  calibrate_method=method, extra_options=extra or {})
        if op_types:
            kw["op_types_to_quantize"] = op_types
        quantize_static(str(pre), str(dst), Reader(), **kw)
    return dst


VARIANTS = {
    "as_built": dict(),
    "no_hardsigmoid_mul": dict(op_types=["Conv", "Gemm", "Add", "GlobalAveragePool", "Flatten"]),
    "conv_gemm_only": dict(op_types=["Conv", "Gemm"]),
    "percentile": dict(method=CalibrationMethod.Percentile),
    "entropy": dict(method=CalibrationMethod.Entropy),
    "minmax_n1000": dict(n=1000),
    "per_tensor": dict(per_channel=False),
}
out_dir.mkdir(parents=True, exist_ok=True)
print(f"{key} fp32: PublicTest[:1000] accuracy {accuracy(src):.4f}", flush=True)
for v in wanted or VARIANTS:
    t0 = time.perf_counter()
    try:
        dst = build(out_dir / f"{key}_{v}.onnx", **VARIANTS[v])
        print(f"{key} int8 {v:20s}: accuracy {accuracy(dst):.4f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"{key} int8 {v:20s}: failed: {type(e).__name__}: {e}", flush=True)
