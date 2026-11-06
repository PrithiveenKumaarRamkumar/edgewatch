"""Frame sources: Raspberry Pi camera (Picamera2), USB/RTSP cameras and video files (OpenCV).

Every frame carries `t`, the time base used everywhere else: monotonic seconds for live
sources and media time for files, so replaying a recorded clip produces the same event
timings as the live camera would have.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import mono


@dataclass
class Frame:
    image: np.ndarray  # BGR, HxWx3
    t: float
    wall: float
    index: int


class OpenCVSource:
    """USB camera index, RTSP/HTTP URL or video file."""

    def __init__(self, source, width: int | None = None, height: int | None = None, fps: float | None = None,
                 realtime: bool = True, loop: bool = False):
        import cv2

        self._cv2 = cv2
        src = int(source) if isinstance(source, int) or str(source).isdigit() else str(source)
        self.is_file = isinstance(src, str) and Path(src).exists()
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        if not self.is_file:
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
        self.realtime = realtime
        self.loop = loop
        self.name = f"file:{Path(src).name}" if self.is_file else f"opencv:{src}"
        self._index = 0
        self._start_wall: float | None = None
        self._loops = 0

    @property
    def frame_count(self) -> int:
        return int(self.cap.get(self._cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else -1

    def read(self) -> Frame | None:
        ok, img = self.cap.read()
        if not ok and self.is_file and self.loop:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
            self._loops += 1
            ok, img = self.cap.read()
        if not ok:
            return None
        if self.is_file:
            t = self._index / self.fps
            if self.realtime:
                if self._start_wall is None:
                    self._start_wall = time.perf_counter()
                delay = self._start_wall + t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        else:
            t = mono()
        frame = Frame(img, t, time.time(), self._index)
        self._index += 1
        return frame

    def close(self) -> None:
        self.cap.release()


class Picamera2Source:
    """Raspberry Pi camera via Picamera2. 'RGB888' gives BGR byte order, which is what OpenCV expects."""

    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30):
        from picamera2 import Picamera2

        self.cam = Picamera2()
        config = self.cam.create_video_configuration(
            main={"size": (int(width), int(height)), "format": "RGB888"},
            controls={"FrameRate": float(fps)}, buffer_count=4)
        self.cam.configure(config)
        self.cam.start()
        self.fps = float(fps)
        self.is_file = False
        self.name = "picamera2"
        self._index = 0

    def read(self) -> Frame | None:
        img = self.cam.capture_array("main")
        frame = Frame(np.ascontiguousarray(img[..., :3]), mono(), time.time(), self._index)
        self._index += 1
        return frame

    def close(self) -> None:
        self.cam.stop()
        self.cam.close()


def picamera2_available() -> bool:
    try:
        from picamera2 import Picamera2
    except Exception:
        return False
    try:
        return len(Picamera2.global_camera_info()) > 0
    except Exception:
        return False


def open_camera(cfg: dict, source=None, loop: bool = False):
    src = source if source is not None else cfg.get("source", "auto")
    w, h, fps = cfg.get("width"), cfg.get("height"), cfg.get("fps")
    if src in ("auto", None):
        src = "picamera2" if picamera2_available() else 0
    if src == "picamera2":
        return Picamera2Source(w or 1280, h or 720, fps or 30)
    return OpenCVSource(src, w, h, fps, realtime=cfg.get("realtime_files", True), loop=loop)
