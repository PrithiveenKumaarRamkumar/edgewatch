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

_now = time.perf_counter  # the frame cap's only clock; tests replace it


@dataclass
class Frame:
    image: np.ndarray  # BGR, HxWx3
    t: float
    wall: float
    index: int


def is_video_file(src) -> bool:
    """True only for a path naming a regular file (symlinks followed). A camera device path such as IRO's
    /dev/v4l/by-id/... link exists but is not a regular file, so it is a live camera; ints and URLs are not files."""
    return isinstance(src, str) and Path(src).expanduser().is_file()


class OpenCVSource:
    """USB camera index, RTSP/HTTP URL or video file. file_fps: play a video file at this rate instead of its own
    (its frame times and, with realtime, its pacing), e.g. a 15-fps clip as a 30-fps camera. enforce_fps: a live
    camera delivers at most `fps` frames a second even if the driver ignores the request (the rest are `capped`).
    fourcc: the pixel format to ask a live camera for (e.g. "MJPG"), set before the size. IRO's Arducam OV9782 gives
    640x480 only as MJPG; asked for 640x480 without a format, OpenCV gets 1280x720 YUYV at 10 fps (IRO, 2026-11-30)."""

    def __init__(self, source, width: int | None = None, height: int | None = None, fps: float | None = None,
                 realtime: bool = True, loop: bool = False, crop: list | tuple | None = None, drop_late: bool = True,
                 file_fps: float | None = None, enforce_fps: bool = False, fourcc: str | None = None):
        import cv2

        if fourcc is not None and (not isinstance(fourcc, str) or len(fourcc) != 4):
            raise ValueError(f"camera.fourcc must be four characters, such as MJPG (got {fourcc!r})")
        self._cv2 = cv2
        src = int(source) if isinstance(source, int) or str(source).isdigit() else str(Path(str(source)).expanduser()) \
            if not str(source).startswith(("rtsp:", "http:", "https:")) else str(source)
        self.is_file = is_video_file(src)
        self.crop = tuple(int(v) for v in crop) if crop else None  # x0, y0, x1, y1
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        if not self.is_file:
            if fourcc:  # before the size: V4L2 picks the size from the chosen format's own list
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps or 30.0
        if self.is_file and file_fps:
            self.fps = float(file_fps)
        self.realtime = realtime
        self.drop_late = drop_late
        self.dropped = 0
        self.capped = 0
        self._cap_period = 1.0 / fps if enforce_fps and fps and not self.is_file else None
        if self._cap_period:  # the rate it delivers, which `emotion record` writes its video at
            self.fps = min(self.fps, float(fps))
        self._next_due: float | None = None
        self._last_delivery: float | None = None
        self.loop = loop
        self.name = f"file:{Path(src).name}" if self.is_file else f"opencv:{src}"
        self._index = 0
        self._start_wall: float | None = None
        self._loops = 0

    @property
    def frame_count(self) -> int:
        return int(self.cap.get(self._cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else -1

    def read(self) -> Frame | None:
        if self.is_file and self.realtime and self.drop_late and self._start_wall is not None:
            # behave like a live camera: when processing falls behind, skip frames instead of slowing time
            behind = (time.perf_counter() - self._start_wall) - self._index / self.fps
            skipped = 0
            while behind > 1.5 / self.fps and skipped < self.fps:
                if not self.cap.grab():
                    break
                self._index += 1
                skipped += 1
                behind -= 1.0 / self.fps
            self.dropped += skipped
        if self._cap_period:
            ok, img = self._read_capped()
        else:
            ok, img = self.cap.read()
        if not ok and self.is_file and self.loop:
            self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
            self._loops += 1
            ok, img = self.cap.read()
        if not ok:
            return None
        if self.crop:
            x0, y0, x1, y1 = self.crop
            img = img[y0:y1, x0:x1]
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

    def _read_capped(self):
        """Grab until a frame is due, decoding only that one. The first frame is always delivered; after that a frame
        needs 0.75 periods since the last delivery (so buffered frames never leave at one instant) and to be no more
        than a quarter period early for its slot. The schedule keeps its slots, and restarts after a stall."""
        period = self._cap_period
        while True:
            if not self.cap.grab():
                return False, None
            now = _now()
            if self._last_delivery is None or (now - self._last_delivery >= 0.75 * period
                                               and now >= self._next_due - period / 4):
                ok, img = self.cap.retrieve()
                if not ok:
                    return False, None
                if self._next_due is None or now - self._next_due >= period:
                    self._next_due = now + period
                else:
                    self._next_due += period
                self._last_delivery = now
                return True, img
            self.capped += 1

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


DEMO_VIDEO = "~/Downloads/VisionLearning_Project.mp4"
DEMO_CROP = [0, 70, 720, 476]  # the camera feed inside the demo's phone screen recording


def open_camera(cfg: dict, source=None, loop: bool = False):
    """source: picamera2 | auto | camera index | rtsp/http URL | video path | demo (the VisionLearning video,
    cropped to its camera feed so the old dashboard text never reaches the models)."""
    src = source if source is not None else cfg.get("source", "auto")
    w, h, fps = cfg.get("width"), cfg.get("height"), cfg.get("fps")
    loop = loop or bool(cfg.get("loop", False))
    if src in ("auto", None):
        src = "picamera2" if picamera2_available() else 0
    if src == "picamera2":
        return Picamera2Source(w or 1280, h or 720, fps or 30)
    crop = cfg.get("crop")
    if src == "demo":
        src = cfg.get("demo_video") or DEMO_VIDEO
        crop = cfg.get("demo_crop") or DEMO_CROP
        if not Path(src).expanduser().exists():
            raise FileNotFoundError(f"demo video not found at {src} (set camera.demo_video)")
    return OpenCVSource(src, w, h, fps, realtime=cfg.get("realtime_files", True), loop=loop, crop=crop,
                        drop_late=cfg.get("drop_late_frames", True), file_fps=cfg.get("file_fps"),
                        enforce_fps=bool(cfg.get("enforce_fps", False)), fourcc=cfg.get("fourcc"))
