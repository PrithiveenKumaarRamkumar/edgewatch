"""List suspicious quantization parameters in a QDQ graph: zero or non-finite scales, and int32 biases at the
int32 limits; plus all-zero output channels in the float graph's Conv/Gemm weights."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1] + "/src")
from edgewatch import winrt
winrt.ensure_msvc_runtime()
import onnx
from onnx import numpy_helper
q = onnx.load(sys.argv[2])
init = {i.name: numpy_helper.to_array(i) for i in q.graph.initializer}
bad = 0
for n in q.graph.node:
    if n.op_type != "DequantizeLinear":
        continue
    x, s = n.input[0], n.input[1]
    if s in init:
        sc = init[s]
        if not np.all(np.isfinite(sc)) or np.any(sc == 0):
            bad += 1
            print(f"scale problem: {n.name} input {x}: {int((sc == 0).sum())} zero / {int((~np.isfinite(sc)).sum())} non-finite of {sc.size}")
    if x in init and init[x].dtype == np.int32:
        v = init[x]
        lim = (v <= np.iinfo(np.int32).min + 1) | (v >= np.iinfo(np.int32).max - 1)
        if lim.any():
            bad += 1
            print(f"int32 bias at the limit: {x}: {int(lim.sum())} of {v.size} values; scale min {init[s].min():.3g}")
print("suspicious entries:", bad)
f = onnx.load(sys.argv[3])
finit = {i.name: numpy_helper.to_array(i) for i in f.graph.initializer}
for n in f.graph.node:
    if n.op_type in ("Conv", "Gemm") and len(n.input) > 1 and n.input[1] in finit:
        w = finit[n.input[1]]
        axis = 0
        flat = w.reshape(w.shape[axis], -1) if n.op_type == "Conv" else w.reshape(w.shape[0], -1)
        z = int((np.abs(flat).max(axis=1) == 0).sum())
        if z:
            print(f"float {n.op_type} {n.name}: {z} of {flat.shape[0]} output channels have all-zero weights")
