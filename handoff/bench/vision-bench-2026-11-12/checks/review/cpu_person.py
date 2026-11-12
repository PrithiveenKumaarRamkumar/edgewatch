"""Wall and process CPU per YOLOv8n-320 person call (OrtDetector, as the e2e person check builds it), by threads."""
import sys
import time
from pathlib import Path

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch.perception.ort_detector import OrtDetector  # noqa: E402

frame = np.load(Path(repo) / "data/vision_bench/speed/frame.npy")
for threads in (1, 2):
    det = OrtDetector(Path(repo) / "models/yolo/yolov8n_320.onnx", threads=threads)
    for _ in range(10):
        det.detect(frame)
    n, w0, c0 = 0, time.perf_counter(), time.process_time()
    while time.perf_counter() - w0 < 10:
        det.detect(frame); n += 1
    print(f"yolov8n_320 threads={threads}: wall {(time.perf_counter() - w0) / n * 1e3:.1f} ms/call, "
          f"process CPU {(time.process_time() - c0) / n * 1e3:.1f} ms/call ({n} calls)", flush=True)
