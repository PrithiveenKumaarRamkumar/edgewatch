import cv2
import numpy as np
import pytest

from edgewatch import camera
from edgewatch.camera import OpenCVSource, is_video_file, open_camera


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class FakeCapture:
    """A live camera delivering fps_in frames a second whatever CAP_PROP_FPS asks; after a stall, `burst` frames come
    out of the driver's buffer at once (the clock doesn't move)."""

    def __init__(self, clock, fps_in=30.0, n=60):
        self.clock, self.dt, self.n = clock, 1.0 / fps_in, n
        self.sets, self.grabbed, self.retrieved, self.burst = {}, 0, 0, 0

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.sets[prop] = value
        self.order = getattr(self, "order", []) + [prop]
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0.0

    def grab(self):
        if self.grabbed >= self.n:
            return False
        self.grabbed += 1
        if self.burst:
            self.burst -= 1
        else:
            self.clock.t += self.dt
        return True

    def retrieve(self):
        self.retrieved += 1
        return True, np.zeros((480, 640, 3), np.uint8)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        pass


@pytest.fixture
def live(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(camera, "_now", clock)

    def make(src, fps_in=30.0, n=60, **kw):
        cap = FakeCapture(clock, fps_in, n)
        monkeypatch.setattr(cv2, "VideoCapture", lambda s: cap)
        return OpenCVSource(src, **kw), cap

    return make, clock, monkeypatch


def frames(src):
    out = []
    while (f := src.read()) is not None:
        out.append(f)
    return out


def test_only_a_regular_file_is_read_as_a_video_file(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    device = tmp_path / "usb-Arducam_OV9782_USB_Camera-video-index0"
    device.mkdir()                       # exists but isn't a regular file, like a /dev/v4l/by-id link to /dev/video0
    assert is_video_file(str(clip)) and not is_video_file(str(device))
    assert not is_video_file(0) and not is_video_file("rtsp://cam/1")


def test_the_installers_camera_path_is_opened_as_a_live_camera(live, tmp_path):
    make, _, monkeypatch = live
    device = tmp_path / "usb-Arducam_OV9782_USB_Camera-video-index0"
    device.mkdir()
    cap = FakeCapture(Clock())
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: cap)
    src = open_camera({"width": 640, "height": 480, "fps": 15, "enforce_fps": True}, str(device))
    assert not src.is_file
    assert cap.sets == {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FPS: 15}


def test_a_live_camera_gets_its_format_before_its_size(live, tmp_path):
    """IRO's Arducam OV9782 gives 640x480 only as MJPG; without the format OpenCV got 1280x720 YUYV at 10 fps
    (IRO, 2026-11-30). The format must be set first, since V4L2 picks the size from that format's list."""
    make, _, monkeypatch = live
    device = tmp_path / "usb-Arducam_OV9782_USB_Camera-video-index0"
    device.mkdir()
    cap = FakeCapture(Clock())
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: cap)
    open_camera({"width": 640, "height": 480, "fps": 15, "enforce_fps": True, "fourcc": "MJPG"}, str(device))
    assert cap.order[0] == cv2.CAP_PROP_FOURCC
    assert cap.sets[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")
    assert cap.order[1:] == [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS]


class ModeCapture(FakeCapture):
    """A camera that reports a mode of its own choosing, as OpenCV's V4L2 backend does after a fallback."""

    def __init__(self, fourcc, w, h):
        super().__init__(Clock())
        self.mode = (cv2.VideoWriter_fourcc(*fourcc), w, h)

    def get(self, prop):
        return {cv2.CAP_PROP_FOURCC: self.mode[0], cv2.CAP_PROP_FRAME_WIDTH: self.mode[1],
                cv2.CAP_PROP_FRAME_HEIGHT: self.mode[2]}.get(prop, super().get(prop))

    def getBackendName(self):
        return "V4L2"


@pytest.mark.parametrize("got, warned", [(("MJPG", 640, 480), False), (("YUYV", 1280, 720), True)])
def test_a_live_camera_reports_the_mode_it_really_got(got, warned, tmp_path, monkeypatch, capsys):
    """IRO, 2026-11-30: asked for 640x480 without MJPG, OpenCV fell back to 1280x720 YUYV with no error."""
    device = tmp_path / "usb-Arducam_OV9782_USB_Camera-video-index0"
    device.mkdir()
    cap = ModeCapture(*got)
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: cap)
    src = open_camera({"width": 640, "height": 480, "fps": 15, "enforce_fps": True, "fourcc": "MJPG"}, str(device))
    assert (src.mode["backend"], src.mode["fourcc"], src.mode["width"], src.mode["height"]) == ("V4L2", *got)
    assert src.mode["driver_fps"] == 30.0
    out = capsys.readouterr().out
    assert ("WARNING" in out) is warned and (src.mode["mismatch"] is not None) is warned
    if warned:
        assert "asked for MJPG, got YUYV" in src.mode["mismatch"] and "asked for 640x480, got 1280x720" in src.mode["mismatch"]


def test_a_video_file_has_no_camera_mode(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: FakeCapture(Clock()))
    assert OpenCVSource(str(clip), 640, 480, 15).mode is None


def test_a_video_file_ignores_the_format(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x")
    cap = FakeCapture(Clock())
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: cap)
    OpenCVSource(str(clip), 640, 480, 15, fourcc="MJPG")
    assert cv2.CAP_PROP_FOURCC not in cap.sets


@pytest.mark.parametrize("bad", ["MJPEG", "MJ", 1196444237])
def test_a_format_that_isnt_four_characters_is_refused(bad, live):
    make, _, _ = live
    with pytest.raises(ValueError, match="four characters"):
        make(0, fourcc=bad)


def test_the_cap_keeps_every_other_frame_of_a_camera_that_ignores_15_fps(live):
    make, _, _ = live
    src, cap = make(0, fps=15, enforce_fps=True)
    got = frames(src)
    assert 29 <= len(got) <= 31 and src.capped == 60 - len(got)
    assert cap.retrieved == len(got)                  # capped frames are never decoded
    assert all(b.t >= a.t for a, b in zip(got, got[1:]))   # frame times never go backwards


def test_the_cap_keeps_every_frame_of_a_camera_that_honours_15_fps(live):
    make, _, _ = live
    src, _ = make(0, fps_in=15.0, n=30, fps=15, enforce_fps=True)
    assert len(frames(src)) == 30 and src.capped == 0


def test_with_the_cap_on_the_source_reports_the_rate_it_delivers(live):
    make, _, _ = live
    src, _ = make(0, fps=15, enforce_fps=True)        # the driver reports 30, whatever was asked
    assert src.fps == 15                              # emotion record writes its video at this rate
    src, _ = make(0, fps=15)
    assert src.fps == 30                              # without the cap, the driver's figure as before


@pytest.mark.parametrize("late", [0.5, 0.9, 1.0, 1.1, 6.5])   # periods past the deadline: around the tolerance and the reset
def test_after_a_stall_the_cap_delivers_one_buffered_frame_then_resumes_its_spacing(live, late):
    make, clock, _ = live
    period = 1 / 15
    src, cap = make(0, n=120, fps=15, enforce_fps=True)
    for _ in range(5):
        src.read()
    clock.t += period * (1 + late)                    # the loop stalled: the next deadline passed `late` periods ago
    cap.burst = 4                                     # four frames wait in the driver, all at this instant
    stalled_at = clock.t
    times = []
    for _ in range(10):
        assert src.read() is not None
        times.append(clock.t)
    assert times[0] == stalled_at                     # a buffered frame leaves at once, before the clock moves
    assert min(b - a for a, b in zip(times, times[1:])) >= 0.75 * period - 1e-9


def test_a_camera_without_the_key_is_not_capped(live):
    make, _, _ = live
    src, _ = make(0, fps=15)
    assert len(frames(src)) == 60 and src.capped == 0


def test_a_video_file_ignores_the_cap(tmp_path):
    clip = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.release()
    src = open_camera({"fps": 15, "enforce_fps": True, "realtime_files": False}, str(clip))
    assert src.is_file and len(frames(src)) == 10 and src.capped == 0
