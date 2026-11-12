"""Per-tensor SQNR between a float graph and its QDQ copy (onnxruntime.quantization.qdq_loss_debug), in graph order;
prints the first tensors whose cross-model SQNR falls below 10 dB, with the local Q->DQ error."""
import sys
from pathlib import Path
import numpy as np
repo, fp, qp = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(repo / "src"))
from edgewatch import winrt
winrt.ensure_msvc_runtime()
import onnx
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.qdq_loss_debug import (collect_activations, compute_activation_error,
                                                     create_activation_matching,
                                                     modify_model_output_intermediate_tensors)
from edgewatch.bench.vision_data import load_fer
from edgewatch.emotion.catalog import CLASSIFIERS
from edgewatch.emotion.onnx_classifier import preprocess_spec
spec = CLASSIFIERS["mobilenetv3_small"]
data = load_fer(repo / "data" / "vision_bench" / "fer2013.npz")
xv = preprocess_spec(spec, [np.repeat(p[..., None], 3, axis=2) for p in data.pixels[data.rows("PublicTest")[:16]]])
name = onnx.load(fp).graph.input[0].name
class R(CalibrationDataReader):
    def __init__(self): self.it = iter(xv)
    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {name: x[None]}
fa, qa = fp.replace(".onnx", "_aug.onnx"), qp.replace(".onnx", "_aug.onnx")
modify_model_output_intermediate_tensors(fp, fa)
modify_model_output_intermediate_tensors(qp, qa)
err = compute_activation_error(create_activation_matching(collect_activations(qa, R()), collect_activations(fa, R())))
order = [o for n in onnx.load(fp).graph.node for o in n.output]
shown = 0
for t in order:
    if t in err and "xmodel_err" in err[t]:
        x = err[t]["xmodel_err"]; q = err[t].get("qdq_err", float("nan"))
        if x < 10 or shown < 3:
            print(f"{t:60s} xmodel SQNR {x:7.2f} dB  local qdq SQNR {q:7.2f} dB")
            shown += 1
        if shown >= 14:
            break
