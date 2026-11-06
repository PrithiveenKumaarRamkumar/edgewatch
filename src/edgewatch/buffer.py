"""Rolling frame buffer: the last `window_s` seconds at `fps`, JPEG-compressed in memory.

20 s at 10 fps is 200 frames of ~50 KB, so about 10 MB regardless of camera resolution.
"""
from __future__ import annotations

import bisect
import threading
from collections import deque
from dataclasses import dataclass, field

from .camera import Frame
from .util import decode_jpeg, encode_jpeg


@dataclass
class BufferedFrame:
    t: float
    wall: float
    index: int
    jpeg: bytes
    size: tuple[int, int]  # (w, h) of the stored image
    tracks: list[dict] = field(default_factory=list)  # [{"id", "label", "box"}] at capture time

    def image(self):
        return decode_jpeg(self.jpeg)


class FrameBuffer:
    def __init__(self, window_s: float = 20.0, fps: float = 10.0, jpeg_quality: int = 85, max_side: int | None = 768):
        self.window_s = float(window_s)
        self.period = 1.0 / float(fps) if fps else 0.0
        self.quality = jpeg_quality
        self.max_side = max_side
        self._frames: deque[BufferedFrame] = deque()
        self._lock = threading.Lock()
        self._last_t: float | None = None

    def offer(self, frame: Frame, tracks: list | None = None) -> bool:
        """Store the frame if it is due at the buffer's rate. Returns True when stored."""
        if self._last_t is not None and frame.t - self._last_t < self.period * 0.95:
            return False
        jpeg = encode_jpeg(frame.image, self.quality, self.max_side)
        h, w = frame.image.shape[:2]
        scale = 1.0
        if self.max_side and max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
        snap = [{"id": tr.id, "label": tr.label, "box": [round(v * scale, 1) for v in tr.box]} for tr in (tracks or [])]
        bf = BufferedFrame(frame.t, frame.wall, frame.index, jpeg, (round(w * scale), round(h * scale)), snap)
        with self._lock:
            self._frames.append(bf)
            self._last_t = frame.t
            cut = frame.t - self.window_s
            while self._frames and self._frames[0].t < cut:
                self._frames.popleft()
        return True

    def __len__(self) -> int:
        return len(self._frames)

    def span(self) -> tuple[float, float] | None:
        with self._lock:
            if not self._frames:
                return None
            return self._frames[0].t, self._frames[-1].t

    def latest(self) -> BufferedFrame | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def nearest(self, t: float, max_gap: float | None = None) -> BufferedFrame | None:
        with self._lock:
            if not self._frames:
                return None
            times = [f.t for f in self._frames]
            i = bisect.bisect_left(times, t)
            cands = [self._frames[j] for j in (i - 1, i) if 0 <= j < len(self._frames)]
        best = min(cands, key=lambda f: abs(f.t - t))
        if max_gap is not None and abs(best.t - t) > max_gap:
            return None
        return best

    def at_offsets(self, t_ref: float, offsets: list[float], max_gap: float = 1.0) -> list[BufferedFrame]:
        """Frames nearest to t_ref + offset for each offset, oldest first, without duplicates."""
        out: list[BufferedFrame] = []
        for off in sorted(offsets):
            f = self.nearest(t_ref + off, max_gap=max_gap)
            if f is not None and all(f.index != g.index for g in out):
                out.append(f)
        return out

    def window(self, t0: float, t1: float) -> list[BufferedFrame]:
        with self._lock:
            return [f for f in self._frames if t0 <= f.t <= t1]
