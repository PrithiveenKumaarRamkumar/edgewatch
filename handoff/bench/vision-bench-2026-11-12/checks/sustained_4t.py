"""YOLOv8n 640 session.run at the given threads (ORT defaults otherwise), continuously for the given seconds;
prints the p50 of each 10 s window, to see a short-burst turbo settle to the sustained power limit."""
import sys
import time

import numpy as np

repo, threads, seconds = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
sys.path.insert(0, repo + "/src")
from edgewatch import winrt  # noqa: E402

winrt.ensure_msvc_runtime()
import onnxruntime as ort  # noqa: E402

x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
so = ort.SessionOptions()
so.intra_op_num_threads = threads
s = ort.InferenceSession(repo + "/models/yolo/yolov8n_640.onnx", so, providers=["CPUExecutionProvider"])
name = s.get_inputs()[0].name
start = time.perf_counter()
window, w0 = [], start
while time.perf_counter() - start < seconds:
    t0 = time.perf_counter()
    s.run(None, {name: x})
    window.append((time.perf_counter() - t0) * 1000)
    if time.perf_counter() - w0 >= 10:
        print(f"{threads} threads, {time.perf_counter() - start:5.0f} s: p50 {np.median(window):6.1f} ms ({len(window)} runs)",
              flush=True)
        window, w0 = [], time.perf_counter()
