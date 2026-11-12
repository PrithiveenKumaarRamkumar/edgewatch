"""YOLOv8n 640 session.run at 1, 2 and 4 threads (ORT defaults otherwise), with the CPU's real clock from Windows'
'% Processor Performance' counter (100 = the 1.3 GHz nominal clock; turbo goes above 100) sampled during each run."""
import subprocess
import sys
import time

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch import winrt  # noqa: E402

winrt.ensure_msvc_runtime()
import onnxruntime as ort  # noqa: E402

COUNTER = r"\Processor Information(_Total)\% Processor Performance"
x = np.random.default_rng(0).random((1, 3, 640, 640), dtype=np.float32)
for threads in (1, 2, 4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(repo + "/models/yolo/yolov8n_640.onnx", so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for _ in range(5):
        s.run(None, {name: x})
    mon = subprocess.Popen(["typeperf", COUNTER, "-si", "1", "-sc", "10"], stdout=subprocess.PIPE, text=True)
    times, t_end = [], time.perf_counter() + 11
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        s.run(None, {name: x})
        times.append((time.perf_counter() - t0) * 1000)
    out, _ = mon.communicate(timeout=30)
    vals = []
    for line in out.splitlines():
        parts = line.strip().strip('"').split('","')
        if len(parts) == 2:
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
    perf = np.mean(vals) if vals else float("nan")
    print(f"{threads} threads: p50 {np.median(times):.1f} ms over {len(times)} runs; "
          f"% processor performance {perf:.0f} (≈ {perf / 100 * 1.3:.2f} GHz average over all cores' active time)", flush=True)
