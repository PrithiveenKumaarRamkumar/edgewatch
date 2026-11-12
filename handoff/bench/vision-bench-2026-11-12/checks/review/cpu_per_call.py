"""Wall time and process CPU time per detect call, YuNet at 320 px (IRO's size) and MediaPipe, by OpenCV threads."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo + "/src")
from edgewatch.emotion.faces import make_detector  # noqa: E402

frame = np.load(Path(repo) / "data/vision_bench/speed/frame.npy")
for kind, threads in (("yunet", 2), ("yunet", 1), ("yunet", 2)):
    if threads:
        cv2.setNumThreads(threads)
    det = make_detector({"detector": kind, "detect_max_side": 320, "score_threshold": 0.7 if kind == "yunet" else 0.5},
                        Path(repo) / "models/emotion")
    for _ in range(20):
        det.detect(frame)
    n, w0, c0 = 0, time.perf_counter(), time.process_time()
    while time.perf_counter() - w0 < 8:
        det.detect(frame); n += 1
    wall, cpu = (time.perf_counter() - w0) / n * 1e3, (time.process_time() - c0) / n * 1e3
    print(f"{kind} threads={threads}: wall {wall:.2f} ms/call, process CPU {cpu:.2f} ms/call ({n} calls)", flush=True)
    getattr(det, "close", lambda: None)()
