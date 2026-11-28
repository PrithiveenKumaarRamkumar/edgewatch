"""Is a person in view? A YOLOv8n check at 320 px, about twice a second, in a thread of its own.

Inside the face loop this check made the loop skip frames, so it runs beside it: ``submit`` only hands over the
newest due frame and never blocks.
"""
from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..perception.ort_detector import OrtDetector


class PersonCheck:
    def __init__(self, pcfg: dict, model_path: str | Path, detector=None):
        self.every_s = float(pcfg.get("every_s", 0.5))
        self.threads = int(pcfg.get("threads", 1))
        self.score_threshold = float(pcfg.get("score_threshold", 0.45))
        self.model_path = Path(model_path)
        self.calls = 0
        self.skipped = 0
        self.ms: deque = deque(maxlen=60)
        self._detector = detector
        self._t: float | None = None
        self._count: int | None = None
        self._persons: list[dict] = []
        self._error: str | None = None
        self._printed: str | None = None
        self._next_t = -1e18
        self._pending: tuple[np.ndarray, float] | None = None
        self._dead = False                     # turned off: the model didn't load, or an error no call caught
        self._stop = False
        self._cv = threading.Condition()
        self.thread = threading.Thread(target=self._work, name="person-check", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ the loop's side

    def submit(self, img: np.ndarray, t: float) -> None:
        with self._cv:
            if self._stop or self._dead or t < self._next_t:
                return
            self._next_t = t + self.every_s
            if self._pending is not None:
                self.skipped += 1
            self._pending = (img, t)
            self._cv.notify()

    def state(self, now_t: float) -> dict:
        with self._cv:
            return {
                "enabled": True,
                "model": self.model_path.name,
                "every_s": self.every_s,
                "t": self._t,
                "age_s": None if self._t is None else round(now_t - self._t, 2),
                "count": self._count,
                "persons": [dict(p, box=list(p["box"])) for p in self._persons],
                "ms_p50": round(statistics.median(self.ms), 1) if self.ms else None,
                "calls": self.calls,
                "skipped": self.skipped,
                "error": self._error,
            }

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._pending = None
            self._cv.notify_all()
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=2.0)

    # ------------------------------------------------------------------ the worker

    def _report(self, error: str) -> None:
        """Print each new error string once. Only the worker thread calls this, so _printed needs no lock."""
        if error != self._printed:
            self._printed = error
            print(f"[edgewatch] person check: {error}", flush=True)

    def _load(self) -> bool:
        if self._detector is not None:
            return True
        error = None
        if not self.model_path.is_file():
            error = f"model not found: {self.model_path}"
        else:
            try:
                self._detector = OrtDetector(self.model_path, score_threshold=self.score_threshold,
                                             threads=self.threads, spinning=False, classes=("person",))
            except Exception as e:
                error = f"model failed to load: {type(e).__name__}: {e}"
        if error is None:
            return True
        with self._cv:
            self._error, self._dead, self._pending = error, True, None
        self._report(error)
        return False

    def _work(self) -> None:
        """Load the model, then check each due frame. Whatever no call catches turns the check off and is reported in
        state(), so the worker never dies silently."""
        try:
            if not self._load():
                return
            while True:
                with self._cv:
                    while not self._stop and self._pending is None:
                        self._cv.wait()
                    if self._stop:
                        return
                    img, t = self._pending
                    self._pending = None
                self._check(img, t)
        except Exception as e:
            self._fail(e)

    def _check(self, img: np.ndarray, t: float) -> None:
        """One call. When the frame or the detector raises, the call failed: the result is cleared and the next due
        frame tries again. A result that can't be read is a bug, not a failed call, so it raises on to _work."""
        t0 = time.perf_counter()
        persons, count, error = [], None, None
        try:
            h, w = img.shape[:2]
            result = self._detector.detect(img)
        except Exception as e:  # never take the stream down
            error = f"{type(e).__name__}: {e}"
        else:
            found = []                                   # published only once every box is read
            for d in result.detections:
                x1, y1, x2, y2 = map(float, d.box)       # the real detector gives np.float32
                found.append({"box": [round(x1 / w, 3), round(y1 / h, 3),
                                      round((x2 - x1) / w, 3), round((y2 - y1) / h, 3)],
                              "score": round(float(d.score), 2)})
            persons, count = found, len(found)
        ms = (time.perf_counter() - t0) * 1e3
        with self._cv:
            self.ms.append(ms)
            self._count, self._persons, self._error = count, persons, error
            if error is None:
                self._t = t
            self.calls += 1
        if error is not None:
            self._report(error)
        else:
            self._printed = None

    def _fail(self, e: Exception) -> None:
        """Turn the check off: no further calls, no result left over, and the error in state()."""
        error = f"stopped: {type(e).__name__}: {e}"
        with self._cv:
            self._error, self._dead, self._pending = error, True, None
            self._count, self._persons = None, []
        try:
            self._report(error)
        except Exception:  # the print may be what failed
            pass
