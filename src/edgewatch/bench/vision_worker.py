"""Child entry point: `py -m edgewatch.bench.vision_worker '<job json>'` builds one model, times it and
prints one JSON line to stdout (logs go to stderr). See vision_speed.measure for the job format."""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path


def _run(job: dict) -> dict:
    from .. import winrt

    ort = winrt.import_onnxruntime()  # before onnx on an old-runtime Windows machine
    import cv2
    import numpy as np

    from ..emotion import catalog
    from ..emotion.faces import make_detector
    from ..emotion.onnx_classifier import classifier_for
    from ..perception.ort_detector import OrtDetector
    from .sysmon import LoopConditions
    from .vision_speed import detector_ecfg, peak_rss_mb, rss_mb, stats, time_calls

    what, key, threads = job["what"], job.get("key"), job.get("threads")
    max_side = job.get("max_side")
    timing = job.get("timing") or {}
    models_dir, yolo_dir = job.get("models_dir"), job.get("yolo_dir")
    rng = np.random.default_rng(0)
    rss_import = rss_mb()
    if threads:  # every job: YuNet runs on OpenCV, and the other models' resizes and colour conversions do too
        cv2.setNumThreads(int(threads))

    infer_ms: list[float] = []
    t0 = time.perf_counter()
    if what == "classifier":
        model = classifier_for(key, models_dir, threads or 1)
        crop = np.load(job["input_npy"]) if job.get("input_npy") else rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
        fn = lambda: model.predict([crop])  # noqa: E731
    elif what == "detector":
        model = make_detector(detector_ecfg(key, max_side, threads), models_dir)
        frame = np.load(job["input_npy"]) if job.get("input_npy") else rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        fn = lambda: model.detect(frame)  # noqa: E731
    elif what == "person":
        model = OrtDetector(Path(yolo_dir) / catalog.PERSON[key].name, threads=threads)
        frame = np.load(job["input_npy"]) if job.get("input_npy") else rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        fn = lambda: infer_ms.append(model.detect(frame).infer_ms)  # noqa: E731
    elif what == "onnx":
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        model = ort.InferenceSession(job["path"], opts, providers=["CPUExecutionProvider"])
        feeds = {}
        for i in model.get_inputs():
            shape = job.get("shape") or [d if isinstance(d, int) else (1 if n == 0 else 64)
                                         for n, d in enumerate(i.shape)]
            feeds[i.name] = rng.random(shape, dtype=np.float32)
        fn = lambda: model.run(None, feeds)  # noqa: E731
    else:
        raise ValueError(f"unknown job kind {what!r}")
    load_s = time.perf_counter() - t0
    rss_load = rss_mb()

    with LoopConditions() as around:    # read before and after the loop: nothing samples beside it to steal time
        latency = time_calls(fn, **timing)
    infer = None
    if what == "person":
        infer = stats(infer_ms[-latency["n"]:])  # the warm-up calls come first
    elif what == "onnx":
        infer = latency
    # rss_peak_mb: the OS's peak resident size of this process over its whole life (imports and loading included),
    # read after the loop; where the OS keeps no such figure, the larger of the RSS after loading and after the loop
    peak = peak_rss_mb()
    peak = peak if peak is not None else max(rss_load, rss_mb())
    close = getattr(model, "close", None)
    if close:
        close()
    return {"what": what, "key": key, "threads": threads, "max_side": max_side, "load_s": load_s,
            "rss_import_mb": rss_import, "rss_load_mb": rss_load, "rss_peak_mb": peak,
            "latency": latency, "infer_latency": infer, "loop": around.result, "error": None}


def main(argv: list[str]) -> int:
    try:
        out, code = _run(json.loads(argv[0])), 0
    except BaseException as e:  # noqa: BLE001 - the parent reads the error from the JSON line
        traceback.print_exc(file=sys.stderr)  # and a person reads the traceback in the worker's stderr
        out, code = {"error": f"{type(e).__name__}: {e}"}, 1
    print(json.dumps(out), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
