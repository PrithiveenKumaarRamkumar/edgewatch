# IRO Companion: Agreed Vision Settings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** IRO's eyes run the vision settings agreed after the benchmark: YuNet 0.7, 1 OpenCV thread, faces from 34 px, the
camera at 15 fps, the person check in its own thread, and both emotion models switchable. Two IRO profiles carry them, and
the service, the installer and `laya-bench` all use those profiles.

**Architecture:** Two YAML profiles, `configs/iro_deepface.yaml` and `configs/iro_fer.yaml` (which builds on the first), hold
every IRO setting. edgewatch gains a person-check worker thread, a correct live-or-file classification of camera sources,
and a frame cap for live cameras. In iro-autonomy, the systemd units, the installer and `laya-bench` point at the profiles,
and `iro doctor` reports what took effect. The benchmark's settings test is frozen on `iro-vision-bench` first, so the
service can lose its `--set` list.

**Tech Stack:** Python 3.11+ (3.14.10 on this laptop), ONNX Runtime 1.31.1, OpenCV 5.0.0.93, NumPy 2.5.4, PyYAML,
pytest 9.2; bash for the installer; systemd user units.

**Spec:** `docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md` (approved 2026-11-27, answer 1a).

## Global Constraints

- **Python and packages:**
  - Python 3.11 or later; the laptop has 3.14.10 and IRO 3.13.5.
  - edgewatch's stack: onnxruntime 1.31.1, opencv-python-headless 5.0.0.93, numpy 2.5.4.
  - iro-autonomy stays standard-library only.
- **Tests** need no camera, microphone or hardware. A test that needs a model file skips when the file is missing.
- **Safety:** never open the webcam or a microphone. Arbiter defaults stay unchanged, and the API stays on 127.0.0.1.
- **Line endings are LF.** `.gitattributes` covers `*.py`, `*.yaml` and `*.sh`; keep `.service` and `.md` files LF too.
- **Run everything as `python -m`.** Unsigned `.exe` files are blocked on this laptop.
  - edgewatch, from the repo root: `.venv/Scripts/python -m pytest <file>`.
  - iro-autonomy, from `iro-autonomy/`: `.venv/Scripts/python -m pytest <file>`.
  - Don't add `-q`: `addopts` already has it, and a second one hides the "N passed" line.
- **Git Bash** blocks `sort`, `timeout` and `tar`. Prefix `git show <ref>:<path>` with `MSYS_NO_PATHCONV=1`.
- **Left unchanged:** `configs/emotion.yaml`, `configs/emotion_fer.yaml`, `src/edgewatch/bench/*` and `docs/VISION_BENCH.md`.
  Task 1 changes exactly one benchmark test, on `iro-vision-bench`.
- **Branches:** work in place on `iro-companion`, with no worktree. Task 1 runs on `iro-vision-bench`, then merges.
- **Commits:**
  - Task 1's commit, push and merge are approved (the user's answer 1a). Nothing else is committed until the user asks.
  - Each task ends by staging its files with `git add`. The controller records `git write-tree` as that task's review
    point.
  - The checkout lives in a temporary Windows profile, so remind the user to have the work pushed before any sign-out.

## Review Focus

The tests below are added to the task that owns each piece of code.

1. **A 30 fps camera behind a stalled pipeline.** Frames pile up in the driver. When the loop resumes, the cap must deliver
   one of the buffered frames, never a burst, and keep frame times monotonic. It must hold whether the deadline passed by
   less than one period or by more. (Task 2,
   `test_after_a_stall_the_cap_delivers_one_buffered_frame_then_resumes_its_spacing`, run at five lateness values.)
2. **The service starts edgewatch from a working directory that isn't the repo root.** The person model's relative path
   must resolve against the repo root. (Task 4, `test_the_person_model_path_is_read_from_the_repo_root`.)
3. **Frame size changes between checks,** for example when the camera renegotiates. Each box fraction must use the size of
   the frame that was checked. (Task 3, `test_boxes_are_fractions_of_the_frame_that_was_checked`.)
4. **An old `iro.env` that quotes its value** (`IRO_EMOTION_CONFIG="configs/emotion.yaml"`). The guard must still see a
   laptop profile. (Task 7, the quoted case of `test_an_old_iro_env_must_name_an_iro_profile`.)
5. **The person check is stopped while a call is still running,** as at service shutdown. `close()` must return within its
   bounded join while the call is still blocked. The worker must then exit without running the pending frame. (Task 3,
   `test_close_returns_while_a_call_is_blocked_and_the_pending_frame_never_runs`.)

## Files

| File | Change | Responsibility |
|---|---|---|
| `tests/test_vision_e2e.py` | modify (on `iro-vision-bench`) | the benchmark's `IRO_SETTINGS` pinned to the 2026-11-13 service list |
| `src/edgewatch/camera.py` | modify | `is_video_file`; live sources get width, height and fps; the `enforce_fps` cap |
| `src/edgewatch/emotion/person.py` | create | `PersonCheck`: the worker thread, its result and its errors |
| `src/edgewatch/emotion/pipeline.py` | modify | creates and closes the check; `/state` "person", "settings" and "capped"; summary and perf rows |
| `src/edgewatch/emotion/verify.py`, `src/edgewatch/cli.py` | create, modify | `emotion verify`: load the profile's two face-pipeline models and run each once, for the installer |
| `configs/iro_deepface.yaml`, `configs/iro_fer.yaml` | create | every IRO setting, once |
| `docs/EMOTION.md`, `docs/EMOTION_FER.md` | modify | a short "On IRO" note |
| `tests/test_camera_live.py` | create | classification and the cap |
| `tests/test_emotion_person.py` | create | the worker and the pipeline with the check |
| `tests/test_iro_profiles.py` | create | the profiles agree, and the laptop profiles are unchanged |
| `tests/test_emotion_verify.py` | create | `emotion verify` |
| `iro-autonomy/systemd/iro-perception.service`, `iro-body.service` | modify | no `--set` in the first; `decider.edgewatch_dir` in the second |
| `iro-autonomy/src/iro/laya_bench.py`, `__main__.py` | modify | `laya-bench` runs the IRO profiles |
| `iro-autonomy/scripts/install_checks.sh` | create | `iro_env_check` and `model_check`, sourced by the installer |
| `iro-autonomy/scripts/install_pi.sh` | modify | profile mapping, pins, no MediaPipe or apt OpenCV, the guard, the model check |
| `iro-autonomy/src/iro/doctor.py` | modify | the eyes section prints the vision settings and the person check |
| `iro-autonomy/README.md` | modify | the emotion, install and "Not verified yet" sections |
| `iro-autonomy/tests/test_units.py`, `test_install.py`, `test_doctor_eyes.py` | create | the units, the installer and the doctor |
| `handoff/bench/iro-companion-2026-11-27/` | create | the measurement script, results and README |

---

## Before Task 1

The tree must be clean before switching branches. The approval lines in the design doc and this plan are uncommitted.

- Ask the user whether to commit them on `iro-companion` (one commit) and push.
- If they'd rather not, run `git stash push -u -m "plan + design approval"` before Task 1 and `git stash pop` after it.

### Task 1: Freeze the benchmark's settings test (on `iro-vision-bench`, then merge)

**Files:**
- Modify: `tests/test_vision_e2e.py:108-113`, on branch `iro-vision-bench`

**Interfaces:**
- Consumes: `edgewatch.bench.vision_e2e.IRO_SETTINGS`, unchanged.
- Produces: `iro-companion` carries the frozen test, so Task 6 can empty the service's `--set` list.

- [ ] **Step 1: Switch to the benchmark branch**

  Run: `git checkout iro-vision-bench && git log -1 --format=%h`
  Expected: the local branch is created and tracks `origin/iro-vision-bench`, at the same commit as
  `git rev-parse --short origin/iro-vision-bench`.

- [ ] **Step 2: Replace `test_iro_settings_are_the_camera_services_overrides` with the frozen test**

```python
# The camera service's --set list when the benchmark ran on IRO (2026-11-13). IRO's service now takes its settings from
# configs/iro_*.yaml (branch iro-companion); the benchmark keeps measuring these, so a rerun compares with 2026-11-13.
IRO_SETTINGS_2026_11_13 = [
    "camera.width=640", "camera.height=480", "camera.fps=30",
    "emotion.detect_max_side=320", "emotion.opencv_threads=2", "emotion.classify_fps=8",
    "incident.voice.enabled=false", "stream.fps=10", "stream.max_side=800",
]


def test_iro_settings_are_the_service_overrides_the_benchmark_measured():
    assert sorted(vision_e2e.IRO_SETTINGS) == sorted(IRO_SETTINGS_2026_11_13)
```

- [ ] **Step 3: Run the file**

  Run: `.venv/Scripts/python -m pytest tests/test_vision_e2e.py`
  Expected: all pass, with no skips other than the existing model-dependent ones.

- [ ] **Step 4: Commit on `iro-vision-bench` and push (approved, answer 1a)**

```bash
git add tests/test_vision_e2e.py
git commit -F - <<'EOF'
Freeze the benchmark's IRO settings test at the 2026-11-13 service list

The test tied vision_e2e.IRO_SETTINGS to iro-perception.service's --set list. On iro-companion the service now takes its
settings from configs/iro_*.yaml, so the benchmark keeps the list it measured on IRO (2026-11-13), and a rerun stays
comparable. The user's answer 1a, 2026-11-27.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
git push origin iro-vision-bench
```

- [ ] **Step 5: Merge into `iro-companion` and push**

```bash
git checkout iro-companion
git merge --no-ff iro-vision-bench -m "Merge iro-vision-bench into iro-companion: the benchmark's settings test frozen" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
.venv/Scripts/python -m pytest tests/test_vision_e2e.py
git push origin iro-companion
```

  Expected: the merge is clean, the file passes, and `git rev-parse HEAD` equals `git ls-remote origin refs/heads/iro-companion`.
  Record this commit as **BASE**, the base of every later review diff.

### Task 2: Live sources and the frame cap (`camera.py`)

**Files:**
- Modify: `src/edgewatch/camera.py`: `OpenCVSource.__init__` (lines 30-60), `read` (66-100) and `open_camera` (165-166);
  a new `is_video_file` and `_now`
- Test: `tests/test_camera_live.py`

**Interfaces:**
- Produces:
  - `is_video_file(src) -> bool`;
  - `OpenCVSource(source, width=None, height=None, fps=None, realtime=True, loop=False, crop=None, drop_late=True, file_fps=None, enforce_fps: bool = False)`;
  - `OpenCVSource.capped: int`;
  - `open_camera` passes `enforce_fps=bool(cfg.get("enforce_fps", False))`;
  - a module-level `_now`, a callable returning seconds, which tests replace.

- [ ] **Step 1: Write the failing tests**

```python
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


@pytest.mark.parametrize("late", [0.5, 0.9, 1.0, 1.1, 6.5])   # periods past the deadline: around the tolerance and the reset
def test_after_a_stall_the_cap_delivers_one_buffered_frame_then_resumes_its_spacing(live, late):
    make, clock, _ = live
    period = 1 / 15
    src, cap = make(0, n=120, fps=15, enforce_fps=True)
    for _ in range(5):
        src.read()
    clock.t += period * (1 + late)                    # the loop stalled: the next deadline passed `late` periods ago
    cap.burst = 4                                     # four frames wait in the driver, all at this instant
    times = []
    for _ in range(10):
        assert src.read() is not None
        times.append(clock.t)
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
```

  A live `Frame.t` comes from `mono()`. Two frames can carry the same time, so the third test checks that frame times
  never go backwards rather than that they strictly increase.

- [ ] **Step 2: Run them to see them fail**

  Run: `.venv/Scripts/python -m pytest tests/test_camera_live.py`
  Expected: an import error, `cannot import name 'is_video_file'`.

- [ ] **Step 3: Implement in `src/edgewatch/camera.py`**

  - **Clock:** `_now = time.perf_counter` at module level. The cap reads time only through `_now()`.
  - **`is_video_file(src) -> bool`:** True only for a `str` path naming a regular file
    (`Path(src).expanduser().is_file()`, which follows symlinks). False for ints and URLs.
  - **`OpenCVSource.__init__`:**
    - `self.is_file = is_video_file(src)`, replacing `Path(src).exists()` at line 38;
    - a new keyword `enforce_fps=False`;
    - `self.capped = 0`;
    - a cap period of `1/fps` only when `enforce_fps and fps and not self.is_file`, else none;
    - `self._next_due = None`.
  - **`read()` on a live source with a cap period:**
    - loop `cap.grab()`, with `now = _now()` after each grab;
    - deliver the first frame. After that, deliver only when both hold:
      - at least `0.75 * period` has passed since the last delivery. This stops two buffered frames going out at the
        same instant (Codex's 2026-11-27 review);
      - `now >= _next_due - period / 4`.

      Delivery goes through `cap.retrieve()`;
    - otherwise add one to `capped` and grab again;
    - after a delivery, `_next_due` becomes `_next_due + period` when `now - _next_due < period`, else `now + period`.
      That keeps a schedule without drift and restarts it after a stall.
    - Everything else in `read()` (files, crop, `Frame` creation) is unchanged.
  - **`open_camera`:** pass `enforce_fps=bool(cfg.get("enforce_fps", False))` to `OpenCVSource`.

- [ ] **Step 4: Run the new tests and the camera tests that existed before**

  Run: `.venv/Scripts/python -m pytest tests/test_camera_live.py tests/test_vision_e2e.py tests/test_emotion.py`
  Expected: all pass.

- [ ] **Step 5: Stage**

  Run: `git add src/edgewatch/camera.py tests/test_camera_live.py`

### Task 3: The person-check worker (`person.py`)

**Files:**
- Create: `src/edgewatch/emotion/person.py`
- Test: `tests/test_emotion_person.py` (the worker part)

**Interfaces:**
- Consumes:
  - `edgewatch.perception.ort_detector.OrtDetector(onnx_path, score_threshold, iou_threshold, classes, labels, threads, spinning)`;
  - `DetectResult.detections`, a list of `Detection(label, score, box=(x1, y1, x2, y2), cls_id)`.
- Produces `PersonCheck(pcfg: dict, model_path: str | Path, detector=None)`:
  - `.submit(img: np.ndarray, t: float) -> None`, which never blocks;
  - `.state(now_t: float) -> dict` with the keys `enabled`, `model`, `every_s`, `t`, `age_s`, `count`, `persons` (each
    `{"box": [x, y, w, h] as fractions, 3 dp, "score": 2 dp}`), `ms_p50`, `calls`, `skipped` and `error`;
  - **before the first result**, which is the normal state at startup: `t`, `age_s`, `count` and `ms_p50` are `None`,
    `persons` is `[]`, `calls` and `skipped` are 0, and `error` is `None` unless loading failed;
  - `.close() -> None`, which signals the worker to stop and joins for at most 2 s;
  - the attributes `.calls: int` (every attempted call), `.ms` (a `deque`, maxlen 60), `.model_path: Path` and
    `.thread: threading.Thread`;
  - `edgewatch.emotion.person.OrtDetector` is imported at module level, so tests can replace it.

- [ ] **Step 1: Write the failing tests**

```python
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from edgewatch.emotion.person import PersonCheck
from edgewatch.perception.base import Detection, DetectResult

ROOT = Path(__file__).resolve().parents[1]
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12902400\n"


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError("condition not met in time")


def frame(i, w=640, h=480):
    return np.full((h, w, 3), i % 256, np.uint8)


class FakePersonDetector:
    """Stands in for OrtDetector: records each frame's marker value; optional delay, a gate (a threading.Event) that
    blocks the call until the test sets it, and failure on given call numbers."""

    def __init__(self, *args, delay=0.0, gate=None, fail_on=(), **kwargs):
        self.seen, self.delay, self.gate, self.fail_on = [], delay, gate, set(fail_on)

    def detect(self, img):
        self.seen.append(int(img[0, 0, 0]))
        if self.gate is not None:
            self.gate.wait()
        if self.delay:
            time.sleep(self.delay)
        if len(self.seen) in self.fail_on:
            raise RuntimeError("boom")
        return DetectResult([Detection("person", 0.9, (64.0, 48.0, 320.0, 432.0), 0)])


def test_checks_run_on_frame_time_twice_a_second():
    det = FakePersonDetector()
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    try:
        for i in range(30):                                   # 2 s of a 15 fps camera
            calls = pc.calls
            pc.submit(frame(i), i / 15)
            if i in (0, 8, 16, 24):
                wait_for(lambda: pc.calls == calls + 1)
        assert det.seen == [0, 8, 16, 24]
    finally:
        pc.close()


def test_a_busy_check_never_blocks_the_loop_and_the_newest_due_frame_wins():
    det = FakePersonDetector(delay=0.3)
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    try:
        pc.submit(frame(0), 0.0)
        wait_for(lambda: det.seen == [0])                     # the first call is running
        t0 = time.perf_counter()
        pc.submit(frame(1), 0.5)
        pc.submit(frame(2), 1.0)
        assert time.perf_counter() - t0 < 0.05
        wait_for(lambda: pc.calls == 2)
        assert det.seen == [0, 2] and pc.state(1.0)["skipped"] == 1
    finally:
        pc.close()


def test_boxes_are_fractions_of_the_frame_that_was_checked():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector())
    try:
        pc.submit(frame(0, 640, 480), 0.0)
        wait_for(lambda: pc.calls == 1)
        st = pc.state(0.2)
        assert st["count"] == 1 and st["persons"] == [{"box": [0.1, 0.1, 0.4, 0.8], "score": 0.9}]
        assert (st["t"], st["age_s"], st["error"]) == (0.0, 0.2, None)
        pc.submit(frame(1, 1280, 720), 0.5)
        wait_for(lambda: pc.calls == 2)
        assert pc.state(0.5)["persons"][0]["box"] == [0.05, 0.067, 0.2, 0.533]
    finally:
        pc.close()


def test_a_failing_call_clears_the_result_and_the_next_due_frame_recovers():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector(fail_on={2}))
    try:
        for i, t in enumerate((0.0, 0.5, 1.0)):
            pc.submit(frame(i), t)
            wait_for(lambda: pc.calls == i + 1)
            st = pc.state(t)
            if i == 1:
                assert st["count"] is None and st["persons"] == [] and "boom" in st["error"]
        assert st["count"] == 1 and st["error"] is None
    finally:
        pc.close()


def test_a_model_that_wont_load_turns_the_check_off(tmp_path):
    pointer = tmp_path / "yolov8n_320.onnx"
    pointer.write_text(LFS_POINTER)
    pc = PersonCheck({"every_s": 0.5}, pointer)
    try:
        wait_for(lambda: pc.state(0.0)["error"])
        assert pc.state(0.0)["error"].startswith("model failed to load")
        pc.submit(frame(0), 0.0)
        assert pc.calls == 0
    finally:
        pc.close()
    missing = PersonCheck({"every_s": 0.5}, tmp_path / "absent.onnx")
    try:
        wait_for(lambda: missing.state(0.0)["error"])
        assert missing.state(0.0)["error"] == f"model not found: {tmp_path / 'absent.onnx'}"
    finally:
        missing.close()


def test_before_its_first_result_the_check_reports_nothing_yet():
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=FakePersonDetector())
    try:
        st = pc.state(3.0)
        assert {k: st[k] for k in ("t", "age_s", "count", "persons", "ms_p50", "calls", "skipped", "error")} == \
            {"t": None, "age_s": None, "count": None, "persons": [], "ms_p50": None, "calls": 0, "skipped": 0, "error": None}
    finally:
        pc.close()


def test_close_returns_while_a_call_is_blocked_and_the_pending_frame_never_runs():
    gate = threading.Event()
    det = FakePersonDetector(gate=gate)
    pc = PersonCheck({"every_s": 0.5}, "unused.onnx", detector=det)
    pc.submit(frame(0), 0.0)
    wait_for(lambda: det.seen == [0])                     # the call is running, blocked on the gate
    pc.submit(frame(1), 0.5)                              # a due frame waits behind it
    t0 = time.perf_counter()
    pc.close()
    assert time.perf_counter() - t0 < 2.5                 # a bounded join, not a wait for the call
    assert not gate.is_set() and pc.thread.is_alive()
    gate.set()
    pc.thread.join(timeout=3)
    assert not pc.thread.is_alive() and det.seen == [0]   # it saw the stop and skipped the pending frame


MODEL = ROOT / "models" / "yolo" / "yolov8n_320.onnx"


@pytest.mark.skipif(not MODEL.is_file() or MODEL.stat().st_size < 1_000_000, reason="yolov8n_320.onnx not pulled (git lfs pull)")
def test_the_real_person_model_runs_in_its_thread():
    cap = cv2.VideoCapture(str(ROOT / "handoff" / "assets" / "faces_test.mp4"))
    ok, img = cap.read()
    cap.release()
    assert ok
    pc = PersonCheck({"every_s": 0.5, "threads": 1}, MODEL)
    try:
        pc.submit(img, 0.0)
        wait_for(lambda: pc.calls == 1, timeout=20)
        st = pc.state(0.0)
        assert st["error"] is None and isinstance(st["count"], int) and st["ms_p50"] > 0
    finally:
        pc.close()
```

- [ ] **Step 2: Run them to see them fail**

  Run: `.venv/Scripts/python -m pytest tests/test_emotion_person.py`
  Expected: an import error for `edgewatch.emotion.person`.

- [ ] **Step 3: Implement `PersonCheck` in `src/edgewatch/emotion/person.py`**

  - **Defaults:** `every_s` 0.5, `threads` 1, `score_threshold` 0.45.
  - **Pattern:** copy `StructureView`'s worker (`structure.py:217-241`): a `threading.Condition`, one pending
    `(img, t)` slot, and a daemon thread named `"person-check"`.
  - **`submit`** decides what is due, by frame time:
    - a frame is due when `t >= next_t`, and then `next_t = t + every_s`;
    - a due frame replaces any pending one, adding one to `skipped`;
    - a frame that isn't due is ignored.
  - **The worker loads the model in its own thread, and that is the first thing it does.** It tries the load even if
    `close()` has already been called, so a load error is always recorded.
    - With `detector` given, it uses it, and `model_path` is never opened.
    - A missing file gives the error `"model not found: <path>"`.
    - If `OrtDetector(model_path, score_threshold=..., threads=..., spinning=False, classes=("person",))` raises, the error
      is `"model failed to load: <Type>: <message>"` and the worker returns.
  - **Each call is wrapped in `try`:**
    - a success sets `count`, `persons` (box fractions of that frame's own width and height) and `t`, and clears `error`;
    - a failure sets `count = None`, `persons = []` and `error = "<Type>: <message>"`;
    - either way it adds one to `calls` and appends the call's ms.
  - **Each new error string is printed once,** prefixed `[edgewatch] person check:`.
  - **`close()`** sets the stop flag, notifies the worker and joins for at most 2 s. After a call, the worker checks the
    stop flag before it takes a pending frame.

- [ ] **Step 4: Run the tests**

  Run: `.venv/Scripts/python -m pytest tests/test_emotion_person.py`
  Expected: all pass. The real-model test runs here, since `models/` is pulled.

- [ ] **Step 5: Stage**

  Run: `git add src/edgewatch/emotion/person.py tests/test_emotion_person.py`

### Task 4: The person check in the pipeline, and what `/state` reports

**Files:**
- Modify: `src/edgewatch/emotion/pipeline.py`:
  - `__init__` (lines 58-105): create `self.person`;
  - `step` (130-177): submit, and the perf row;
  - `run` (107-128): close;
  - `state` (254-271) and `summary` (283-288).
- Test: `tests/test_emotion_person.py` (the pipeline part)

**Interfaces:**
- Consumes: `PersonCheck` (Task 3) and `OpenCVSource.capped` (Task 2).
- Produces:
  - `EmotionPipeline.person: PersonCheck | None`;
  - in `state()`: `"person"` (`PersonCheck.state(now_t)`, or `None` when the check is off), a top-level `"capped"`, and
    `"settings"` gaining `score_threshold`, `min_face_px`, `opencv_threads`, `camera_fps` and `enforce_fps`;
  - in `summary()`: `"person_calls"` and `"person_ms"` (`summarize(...)` of `.ms`);
  - perf rows gain `"person_ms"` when the check is on.

- [ ] **Step 1: Write the failing tests** (in `tests/test_emotion_person.py`, beside Task 3's)

```python
import threading

from edgewatch.config import Settings

from test_emotion import FakeCamera, FakeDetector, FakeModel


def make_pipeline(monkeypatch, tmp_path, overrides=(), person_on=True, fake_person=True, model=None):
    from edgewatch.emotion import person
    from edgewatch.emotion import pipeline as P

    monkeypatch.setattr(P, "open_camera", lambda cfg, source, loop=False: FakeCamera())
    monkeypatch.setattr(P, "make_detector", lambda ecfg, d: FakeDetector())
    monkeypatch.setattr(P, "make_classifier", lambda ecfg, d, **kw: FakeModel())
    if fake_person:
        monkeypatch.setattr(person, "OrtDetector", FakePersonDetector)
    if model is None:
        model = tmp_path / "yolov8n_320.onnx"
        model.write_bytes(b"\0" * 2048)
    on = [f"emotion.person_check.enabled=true", f"emotion.person_check.model={Path(model).as_posix()}"] if person_on else []
    s = Settings.load("configs/emotion.yaml", overrides=["emotion.describe.vlm=none", *on, *overrides], root=ROOT)
    return P.EmotionPipeline(s, run_dir=tmp_path / "run")


def test_the_pipeline_runs_the_person_check_beside_the_faces(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path)
    try:
        for i in range(30):
            calls = p.person.calls
            p.step(frame(i), i / 15)
            if i in (0, 8, 16, 24):
                wait_for(lambda: p.person.calls == calls + 1)
        st = p.state()
        assert st["person"]["count"] == 1 and st["person"]["calls"] == 4 and st["faces"]
        assert p.summary()["person_calls"] == 4
    finally:
        p.person.close()


def test_the_person_check_is_off_unless_a_profile_turns_it_on(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path, person_on=False)
    assert p.person is None
    p.run()
    assert p.state()["person"] is None
    assert not any(t.name == "person-check" for t in threading.enumerate())


def test_an_invalid_person_model_never_stops_the_faces(monkeypatch, tmp_path):
    pointer = tmp_path / "yolov8n_320.onnx"
    pointer.write_text(LFS_POINTER)
    p = make_pipeline(monkeypatch, tmp_path, fake_person=False, model=pointer)
    summary = p.run()
    assert summary["frames"] == 60 and summary["faces_seen"] == 1
    assert p.state()["person"]["error"].startswith("model failed to load")


def test_state_reports_the_vision_settings_that_took_effect(monkeypatch, tmp_path):
    p = make_pipeline(monkeypatch, tmp_path, overrides=["emotion.score_threshold=0.7", "emotion.min_face_px=34",
                                                        "emotion.opencv_threads=1", "camera.fps=15", "camera.enforce_fps=true"])
    try:
        st = p.state()
        keys = ("score_threshold", "min_face_px", "opencv_threads", "camera_fps", "enforce_fps")
        assert {k: st["settings"][k] for k in keys} == {"score_threshold": 0.7, "min_face_px": 34, "opencv_threads": 1,
                                                        "camera_fps": 15, "enforce_fps": True}
        assert st["capped"] == 0
    finally:
        p.person.close()


def test_the_person_model_path_is_read_from_the_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    p = make_pipeline(monkeypatch, tmp_path, model="models/yolo/yolov8n_320.onnx")
    try:
        assert p.person.model_path == ROOT / "models" / "yolo" / "yolov8n_320.onnx"
    finally:
        p.person.close()
```

- [ ] **Step 2: Run them to see them fail**

  Run: `.venv/Scripts/python -m pytest tests/test_emotion_person.py`
  Expected: the five new tests fail (`AttributeError: 'EmotionPipeline' object has no attribute 'person'`). Task 3's tests
  still pass.

- [ ] **Step 3: Implement in `pipeline.py`**

  - **`__init__`:** `pcfg = ecfg.get("person_check") or {}`. When `pcfg.get("enabled")`, create
    `self.person = PersonCheck(pcfg, settings.path(pcfg.get("model", "models/yolo/yolov8n_320.onnx")))`; otherwise
    `None`.
  - **`step()`:** call `self.person.submit(img, t)` right after the structure view's submit and before face detection.
  - **`run()`'s `finally`:** close the check.
  - **`state()`:**
    - `"person": self.person.state(t) if self.person else None`;
    - `"capped": getattr(self.camera, "capped", 0)`;
    - `"settings"` gains `score_threshold` (`ecfg.get("score_threshold")`), `min_face_px` (`self.min_face_px`),
      `opencv_threads` (the configured value), `camera_fps` (`cfg["camera"].get("fps")`) and `enforce_fps`
      (`bool(cfg["camera"].get("enforce_fps", False))`).
  - **`summary()`:** `person_calls` and `person_ms`.
  - **The perf row:** `person_ms` when the check is on.

- [ ] **Step 4: Run the pipeline tests**

  Run: `.venv/Scripts/python -m pytest tests/test_emotion_person.py tests/test_emotion.py tests/test_emotion_fer.py`
  Expected: all pass.

- [ ] **Step 5: Stage**

  Run: `git add src/edgewatch/emotion/pipeline.py tests/test_emotion_person.py`

### Task 5: The IRO profiles

**Files:**
- Create: `configs/iro_deepface.yaml`, `configs/iro_fer.yaml`
- Modify: `docs/EMOTION.md`, `docs/EMOTION_FER.md` (a short "On IRO" section each)
- Test: `tests/test_iro_profiles.py`

**Interfaces:**
- Consumes: the keys `camera.enforce_fps` (Task 2) and `emotion.person_check.*` (Tasks 3-4).
- Produces: the profile paths `configs/iro_fer.yaml` and `configs/iro_deepface.yaml`, used by Tasks 6, 7 and 9.

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path

import pytest

from edgewatch.config import Settings

ROOT = Path(__file__).resolve().parents[1]
IRO = {"camera.width": 640, "camera.height": 480, "camera.fps": 15, "camera.enforce_fps": True,
       "emotion.detector": "yunet", "emotion.score_threshold": 0.7, "emotion.detect_max_side": 320,
       "emotion.opencv_threads": 1, "emotion.min_face_px": 34, "emotion.classify_fps": 8,
       "emotion.person_check.enabled": True, "emotion.person_check.model": "models/yolo/yolov8n_320.onnx",
       "emotion.person_check.every_s": 0.5, "emotion.person_check.threads": 1,
       "emotion.person_check.score_threshold": 0.45, "incident.voice.enabled": False,
       "stream.fps": 10, "stream.max_side": 800, "api.host": "127.0.0.1", "api.port": 8765}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def profile(name):
    return flat(Settings.load(f"configs/{name}.yaml", root=ROOT).pipeline)


@pytest.mark.parametrize("name", ["iro_fer", "iro_deepface"])
def test_each_iro_profile_carries_every_agreed_setting(name):
    p = profile(name)
    assert {k: p.get(k) for k in IRO} == IRO


def test_the_two_iro_profiles_differ_only_in_the_emotion_model():
    fer, deep = profile("iro_fer"), profile("iro_deepface")
    assert {k for k in fer.keys() | deep.keys() if fer.get(k) != deep.get(k)} == {"emotion.backend", "emotion.ferplus_model"}
    assert (fer["emotion.backend"], deep["emotion.backend"]) == ("ferplus", "onnx")


def test_the_laptop_profiles_are_unchanged():
    fer, deep = profile("emotion_fer"), profile("emotion")
    assert (fer["emotion.detector"], fer["emotion.score_threshold"]) == ("mediapipe", 0.5)
    assert (deep["emotion.detector"], deep["emotion.score_threshold"], deep["emotion.min_face_px"],
            deep["emotion.opencv_threads"], deep["camera.width"], deep["camera.fps"]) == ("yunet", 0.9, 40, "auto", 1280, 30)
    assert not any(k.startswith(("emotion.person_check", "camera.enforce_fps")) for k in (*fer, *deep))
```

- [ ] **Step 2: Run them to see them fail**

  Run: `.venv/Scripts/python -m pytest tests/test_iro_profiles.py`
  Expected: `FileNotFoundError` for `configs/iro_fer.yaml`.

- [ ] **Step 3: Create the two profiles**

  **`configs/iro_deepface.yaml`:**
  - `base: emotion.yaml`, then exactly the `IRO` keys from the test.
  - A header comment that:
    - names the agreement (`docs/VISION_BENCH.md`, sections 3, 6 and 7: 1a, 2a, 3b);
    - says `iro_fer.yaml` builds on this file;
    - gives the RetinaFace fallback, `--set emotion.detector=retinaface --set emotion.detector_threads=1`.
  - The API keys come from `emotion.yaml`, so don't repeat them.

  **`configs/iro_fer.yaml`:** `base: iro_deepface.yaml`, plus `emotion.backend: ferplus` and
  `emotion.ferplus_model: models/emotion/ferplus_pd.onnx`. Its comment says YuNet replaces MediaPipe for IRO, while
  `emotion_fer.yaml` keeps MediaPipe for the laptop.

  **The "On IRO" notes,** about 4 lines each:
  - `docs/EMOTION.md` names `configs/iro_deepface.yaml`;
  - `docs/EMOTION_FER.md` names `configs/iro_fer.yaml`;
  - each says why the settings differ from the laptop's.

- [ ] **Step 4: Run the tests**

  Run: `.venv/Scripts/python -m pytest tests/test_iro_profiles.py tests/test_vision_e2e.py`
  Expected: all pass. `test_vision_e2e`'s count of 7 configs under `configs/vision/` is unaffected.

- [ ] **Step 5: Stage**

  Run: `git add configs/iro_deepface.yaml configs/iro_fer.yaml tests/test_iro_profiles.py docs/EMOTION.md docs/EMOTION_FER.md`

### Task 6: iro-autonomy runs the IRO profiles (units, `laya-bench`)

**Files:**
- Modify: `iro-autonomy/systemd/iro-perception.service`: comments (lines 1-5 and 14-15) and ExecStart (16-20)
- Modify: `iro-autonomy/systemd/iro-body.service:13`
- Modify: `iro-autonomy/src/iro/laya_bench.py`: lines 9-11 (the docstring), 36 and 59
- Modify: `iro-autonomy/src/iro/__main__.py:71-72`
- Test: `iro-autonomy/tests/test_units.py`

**Interfaces:**
- Consumes: the profile paths from Task 5, and `iro.config.parse_value(raw) -> Any`.
- Produces: `laya_bench.EMOTION_CONFIGS == {"deepface": "configs/iro_deepface.yaml", "fer": "configs/iro_fer.yaml"}`.

- [ ] **Step 1: Write the failing tests**

```python
import shlex
from pathlib import Path

import pytest

from iro import config, laya_bench

HERE = Path(__file__).resolve().parents[1]


def exec_start(unit: str) -> list[str]:
    text = (HERE / "systemd" / unit).read_text(encoding="utf-8").replace("\\\n", " ")
    line = next(x for x in text.splitlines() if x.startswith("ExecStart="))
    return shlex.split(line[len("ExecStart="):])


def test_the_eyes_unit_leaves_every_setting_to_the_iro_profile():
    args = exec_start("iro-perception.service")
    assert "--set" not in args
    assert args[args.index("--config") + 1] == "${IRO_EMOTION_CONFIG}" and args[-2:] == ["--source", "${IRO_CAMERA}"]


def test_the_body_unit_points_the_decider_at_the_installers_edgewatch():
    args = exec_start("iro-body.service")
    key, _, raw = args[args.index("--set") + 1].partition("=")
    assert (key, raw) == ("decider.edgewatch_dir", '"@EDGEWATCH@"')
    assert config.parse_value(raw.replace("@EDGEWATCH@", "/home/irorobo/edgewatch")) == "/home/irorobo/edgewatch"


def test_laya_bench_runs_the_iro_profiles():
    assert laya_bench.EMOTION_CONFIGS == {"deepface": "configs/iro_deepface.yaml", "fer": "configs/iro_fer.yaml"}
    ew = HERE.parent
    if not (ew / "configs" / "emotion.yaml").is_file():
        pytest.skip("not inside an edgewatch checkout")
    assert all((ew / c).is_file() for c in laya_bench.EMOTION_CONFIGS.values())
```

- [ ] **Step 2: Run them to see them fail**

  Run: `cd iro-autonomy && .venv/Scripts/python -m pytest tests/test_units.py`
  Expected: 3 failures.

- [ ] **Step 3: Change the units and `laya-bench`**

  - **`iro-perception.service`:**
    - ExecStart becomes
      `@EDGEWATCH@/.venv/bin/python -m edgewatch --config ${IRO_EMOTION_CONFIG} emotion run --source ${IRO_CAMERA}`, on
      one line;
    - its comments say every setting lives in `configs/iro_fer.yaml` or `configs/iro_deepface.yaml`.
  - **`iro-body.service`:** ExecStart becomes
    `@ROBOT_PYTHON@ -m iro --config @IRO_HOME@/configs/iro.toml --set 'decider.edgewatch_dir="@EDGEWATCH@"' body`.
  - **`laya_bench.py`:**
    - `EMOTION_CONFIGS` as in Interfaces;
    - the docstring's two lines name the IRO profiles (YuNet 0.7 + deepface / FER-Plus);
    - the missing-config message says to check out `iro-companion`.
  - **`__main__.py`:** the `--emotion` help reads
    `deepface: YuNet 0.7 + deepface (configs/iro_deepface.yaml); fer: YuNet 0.7 + FER-Plus (configs/iro_fer.yaml); both (default)`.

- [ ] **Step 4: Run the iro-autonomy suite**

  Run: `cd iro-autonomy && .venv/Scripts/python -m pytest`
  Expected: 92 passed (89 + 3).

- [ ] **Step 5: Stage**

  Run: `git add iro-autonomy/systemd iro-autonomy/src/iro/laya_bench.py iro-autonomy/src/iro/__main__.py iro-autonomy/tests/test_units.py`

### Task 7: The installer

**Files:**
- Create: `iro-autonomy/scripts/install_checks.sh`
- Create: `src/edgewatch/emotion/verify.py`, and add a `verify` action to `src/edgewatch/cli.py` (the `emotion` parser's
  `choices` at line 457, plus its dispatch next to `check`)
- Modify: `iro-autonomy/scripts/install_pi.sh`:
  - sourcing `install_checks.sh`, then the `iro.env` guard and the profile resolution, all before `1/7`, before anything
    changes;
  - lines 17-22: the profile now comes from `effective_profile`;
  - lines 53-64: apt, the pip pins, and MediaPipe removed;
  - after `emotion install` (line 65): `model_check`, then `emotion verify`. Either one stops the install before any unit
    is written.
- Modify: `iro-autonomy/README.md`:
  - the emotion paragraph (lines 86-90);
  - "What it sets up" (lines 193-204);
  - "Not verified yet", the MediaPipe bullet (lines 300-301).
- Test: `iro-autonomy/tests/test_install.py`, and `tests/test_emotion_verify.py` (edgewatch)

**Interfaces:**
- Produces in edgewatch:
  - **`edgewatch.emotion.verify.verify_models(settings) -> tuple[bool, list[str]]`.** It builds the profile's detector
    and classifier the way `EmotionPipeline.__init__` does (`pipeline.py:66-67`), with `make_detector` and
    `make_classifier` imported at module level, and runs each once: `detect` on a blank 640×480 frame, `predict` on one
    blank 48×48 crop.
  - Its lines read `ok    face detector <name>` or `FAIL  face detector: <Type>: <message>`, then the same for
    `emotion model`. Both checks always run.
  - **`python -m edgewatch --config <profile> emotion verify`** prints those lines and exits 0 when both pass, else 1.
- Produces, in `install_checks.sh` (sourced, bash):
  - **`iro_env_check <iro.env path>`** exits with:
    - 0 when the file is missing, has no `IRO_EMOTION_CONFIG` line, or names `configs/iro_fer.yaml` or
      `configs/iro_deepface.yaml` (quotes and surrounding spaces allowed);
    - 2 for `configs/emotion_fer.yaml` or `configs/emotion.yaml`, printing the replacement line
      `IRO_EMOTION_CONFIG=configs/iro_fer.yaml` or `IRO_EMOTION_CONFIG=configs/iro_deepface.yaml`;
    - 3 for any other value, printing that it must name `configs/iro_fer.yaml` or `configs/iro_deepface.yaml`.
  - **`effective_profile <iro.env path> <requested: fer, deepface or empty>`** prints the profile to install and start,
    then exits 0:
    - the IRO profile that `iro.env` names, if it names one;
    - otherwise the mapping of `<requested>`: empty or `fer` gives `configs/iro_fer.yaml`, `deepface` gives
      `configs/iro_deepface.yaml`.

    It exits 4 when `<requested>` is not empty and differs from the profile `iro.env` names. Its message names both: the
    profile in `iro.env` and `IRO_EMOTION=<requested>`. The installer passes `${IRO_EMOTION-}`, so "unset" stays empty.
  - **`model_check <edgewatch dir> <fer|deepface>`** checks each model for being missing or a Git LFS pointer (its first
    line starts `version https://git-lfs`).
    - **The models the face pipeline needs:** `models/emotion/face_detection_yunet_2023mar.onnx`, plus
      `models/emotion/ferplus_pd.onnx` for `fer` or `models/emotion/facial_expression_model_weights.onnx` for
      `deepface`. Each bad one prints `   error: <file> is missing` or `   error: <file> is a Git LFS pointer`, and the
      return is 1.
    - **The person model,** `models/yolo/yolov8n_320.onnx`, is warning-only: `   warning: ...`, since its worker runs
      degraded.
    - With nothing wrong, it prints nothing and returns 0.

- [ ] **Step 1: Write the failing tests**

```python
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
INSTALL, CHECKS = SCRIPTS / "install_pi.sh", SCRIPTS / "install_checks.sh"
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12902400\n"


def find_bash():
    if sys.platform == "win32" and shutil.which("git"):  # Git for Windows' bash; System32's bash.exe is WSL
        exe = Path(shutil.which("git")).resolve().parents[1] / "bin" / "bash.exe"
        if exe.is_file():
            return str(exe)
    return shutil.which("bash")


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")


def run_check(fn, *args):
    return subprocess.run([BASH, "-c", f'source "{CHECKS.as_posix()}"; {fn} "$@"', "check", *args],
                          capture_output=True, text=True)


def test_the_installer_parses_and_installs_what_was_measured():
    for f in (INSTALL, CHECKS):
        assert subprocess.run([BASH, "-n", f.as_posix()]).returncode == 0, f.name
    text = INSTALL.read_text(encoding="utf-8")
    for needed in ("opencv-python-headless==5.0.0.93", "onnxruntime==1.31.1", "numpy==2.5.4",
                   "configs/iro_fer.yaml", "configs/iro_deepface.yaml", "iro_env_check", "model_check"):
        assert needed in text, needed
    assert "mediapipe" not in text and "python3-opencv" not in text and "detector=yunet" not in text


@pytest.mark.parametrize("content,code,expect", [
    (None, 0, ""),
    ("IRO_CAMERA=0\n", 0, ""),
    ("IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n", 0, ""),
    ("IRO_EMOTION_CONFIG=configs/emotion_fer.yaml\n", 2, "IRO_EMOTION_CONFIG=configs/iro_fer.yaml"),
    ('IRO_EMOTION_CONFIG="configs/emotion.yaml"\n', 2, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml"),
    ("IRO_EMOTION_CONFIG=configs/mine.yaml\n", 3, "configs/iro_fer.yaml"),
])
def test_an_old_iro_env_must_name_an_iro_profile(tmp_path, content, code, expect):
    env = tmp_path / "iro.env"
    if content is not None:
        env.write_text(content, newline="\n")
    r = run_check("iro_env_check", env.as_posix())
    assert r.returncode == code and expect in r.stdout


YUNET, FER, DEEP, PERSON = ("models/emotion/face_detection_yunet_2023mar.onnx", "models/emotion/ferplus_pd.onnx",
                            "models/emotion/facial_expression_model_weights.onnx", "models/yolo/yolov8n_320.onnx")


def edgewatch_tree(tmp_path, files: dict) -> Path:
    """An edgewatch tree holding `files`: path -> "real" (4 KB of bytes) or "pointer" (a Git LFS pointer)."""
    ew = tmp_path / "edgewatch"
    for rel, kind in files.items():
        p = ew / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if kind == "pointer":
            p.write_text(LFS_POINTER, newline="\n")
        else:
            p.write_bytes(os.urandom(4096))
    return ew


@pytest.mark.parametrize("emotion,files,code,expect", [
    ("fer", {FER: "real", PERSON: "real"}, 1, ["error", "face_detection_yunet_2023mar.onnx", "missing"]),
    ("fer", {YUNET: "real", FER: "pointer", PERSON: "real"}, 1, ["error", "ferplus_pd.onnx", "Git LFS pointer"]),
    ("deepface", {YUNET: "real", FER: "real", PERSON: "real"}, 1, ["facial_expression_model_weights.onnx", "missing"]),
    ("fer", {YUNET: "real", FER: "real", PERSON: "pointer"}, 0, ["warning", "yolov8n_320.onnx"]),
    ("deepface", {YUNET: "real", DEEP: "real", PERSON: "real"}, 0, []),
])
def test_model_check_stops_on_a_bad_face_model_and_warns_on_a_bad_person_model(tmp_path, emotion, files, code, expect):
    r = run_check("model_check", edgewatch_tree(tmp_path, files).as_posix(), emotion)
    assert r.returncode == code and all(x in r.stdout for x in expect)
    if not expect:
        assert r.stdout.strip() == ""


@pytest.mark.parametrize("content,requested,code,profile", [
    (None, "", 0, "configs/iro_fer.yaml"),
    (None, "deepface", 0, "configs/iro_deepface.yaml"),
    ("IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", "", 0, "configs/iro_deepface.yaml"),   # a rerun keeps deepface
    ("IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n", "fer", 0, "configs/iro_fer.yaml"),
    ("IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", "fer", 4, ""),
])
def test_the_profile_is_the_one_iro_env_names_unless_it_names_none(tmp_path, content, requested, code, profile):
    env = tmp_path / "iro.env"
    if content is not None:
        env.write_text(content, newline="\n")
    r = run_check("effective_profile", env.as_posix(), requested)
    assert r.returncode == code
    if code == 0:
        assert r.stdout.strip() == profile
    else:
        assert "configs/iro_deepface.yaml" in r.stdout and "IRO_EMOTION=fer" in r.stdout


def run_installer(tmp_path, env_line):
    home = tmp_path / "home"
    (home / ".config" / "iro").mkdir(parents=True)
    (home / ".config" / "iro" / "iro.env").write_text(env_line, newline="\n")
    env = {k: v for k, v in os.environ.items() if k != "IRO_EMOTION"}
    env["HOME"] = home.as_posix()                       # the installer only ever sees this throwaway home
    return subprocess.run([BASH, INSTALL.as_posix()], capture_output=True, text=True, env=env)


def test_a_rejected_iro_env_stops_the_installer_before_it_changes_anything(tmp_path):
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/emotion_fer.yaml\n")
    assert r.returncode == 1 and "IRO_EMOTION_CONFIG=configs/iro_fer.yaml" in r.stdout
    assert "== 1/7" not in r.stdout                     # it stopped before its first step


def test_a_valid_iro_env_lets_the_installer_reach_its_checks(tmp_path):
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n")
    assert "== 1/7" in r.stdout and "robot-venv" in r.stdout and r.returncode == 1   # the throwaway home has no ~/robot-venv
    assert "== 2/7" not in r.stdout
```

- [ ] **Step 2: Run them to see them fail**

  Run: `cd iro-autonomy && .venv/Scripts/python -m pytest tests/test_install.py`
  Expected: failures, because `install_checks.sh` doesn't exist yet.

- [ ] **Step 3: Write `install_checks.sh` and change `install_pi.sh`**

  **`install_pi.sh`:**
  - **Right after its variables, before `1/7` and before anything changes:**
    - source `"$IRO_HOME/scripts/install_checks.sh"`;
    - run `iro_env_check "$CONF/iro.env" || { echo "   fix that line in $CONF/iro.env, then run this again"; exit 1; }`;
    - set `EMOTION_CONFIG="$(effective_profile "$CONF/iro.env" "${IRO_EMOTION-}")" || exit 1`, and derive `EMOTION`
      (`fer` or `deepface`) from it.

    Drop the old `case` on `IRO_EMOTION`. The one `EMOTION_CONFIG` drives `emotion install`, `model_check`,
    `emotion verify` and the `IRO_EMOTION_CONFIG` line written in step 4;
  - apt installs `python3-venv` only;
  - pip installs `-e "$EDGEWATCH[local]" "opencv-python-headless==5.0.0.93" "onnxruntime==1.31.1" "numpy==2.5.4"`;
  - delete the MediaPipe install and its four packages, and the `--set emotion.detector=yunet` advice. No lowercase
    `mediapipe`, `python3-opencv` or `detector=yunet` may remain anywhere in `install_pi.sh`, comments included, because
    the test checks the text;
  - after `emotion install`:
    - run `model_check "$EDGEWATCH" "$EMOTION" || { echo "   copy the models above from the laptop, then run this again"; exit 1; }`;
    - then `(cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config "$EMOTION_CONFIG" emotion verify) || exit 1`;
  - the comment at line 14 names branch `iro-companion`.

  **`install_checks.sh`:** a header comment saying it is sourced, and `set -u`-safe functions.

  **edgewatch:**
  - `verify.py` and the `verify` action, as in Interfaces;
  - `tests/test_emotion_verify.py` with three tests:
    - `test_verify_loads_and_runs_the_profiles_models`: fakes replace `verify.make_detector` and `make_classifier`;
      returns `(True, ["ok    face detector fake-faces", "ok    emotion model fake-emotion"])`;
    - `test_verify_reports_a_model_that_wont_load`: a detector factory raising `RuntimeError("bad onnx")`; the first line
      is `FAIL  face detector: RuntimeError: bad onnx` and the result is false;
    - `test_verify_passes_on_iros_fer_plus_profile`: the real models; it skips unless `ferplus_pd.onnx` and the YuNet
      file are each over 100 KB, so a Git LFS pointer skips it.

  **`README.md`:**
  - the emotion paragraph names the IRO profiles and `IRO_EMOTION=fer|deepface`;
  - "What it sets up": pinned OpenCV, ONNX Runtime and NumPy as measured on IRO, no MediaPipe, the model check and the
    `iro.env` guard;
  - "Not verified yet": replace the MediaPipe-wheel bullet with the person check and the camera cap, still unverified on
    IRO.

- [ ] **Step 4: Run the tests**

  Run:
  - `cd iro-autonomy && .venv/Scripts/python -m pytest`
  - then, from the repo root, `.venv/Scripts/python -m pytest tests/test_emotion_verify.py`

  Expected: iro-autonomy 111 passed (92 + 19); the verify tests 3 passed.

- [ ] **Step 5: Stage**

  Run: `git add iro-autonomy/scripts/install_checks.sh iro-autonomy/scripts/install_pi.sh iro-autonomy/README.md iro-autonomy/tests/test_install.py src/edgewatch/emotion/verify.py src/edgewatch/cli.py tests/test_emotion_verify.py`

### Task 8: `iro doctor` shows the vision settings and the person check

**Files:**
- Modify: `iro-autonomy/src/iro/doctor.py:158-175` (`check_perception`)
- Test: `iro-autonomy/tests/test_doctor_eyes.py`

**Interfaces:**
- Consumes: `/state`'s `settings`, `capped` and `person` (Task 4); the `edgewatch` fixture and `make_cfg` from
  `iro-autonomy/tests/conftest.py`.

- [ ] **Step 1: Write the failing tests**

```python
from conftest import make_cfg

from iro import doctor

SETTINGS = {"score_threshold": 0.7, "min_face_px": 34, "opencv_threads": 1, "camera_fps": 15, "enforce_fps": True}


def check(edgewatch, capsys, **state):
    edgewatch.state.update(state)
    r = doctor.Report()
    doctor.check_perception(make_cfg(**{"perception.url": edgewatch.url}), r)
    return r, capsys.readouterr().out


def test_doctor_shows_the_vision_settings_and_the_person_check(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS, capped=12,
                   person={"every_s": 0.5, "count": 1, "ms_p50": 97.0, "age_s": 0.3, "error": None})
    assert "vision: yunet at 0.7, faces from 34 px, 1 OpenCV thread, camera 15 fps (capped), 12 frames capped" in out
    assert "person check every 0.5 s: 1 person, 97 ms per call, last 0.3 s ago" in out
    assert (r.fails, r.warns) == (0, 0)


def test_doctor_warns_on_a_person_check_error_and_says_when_it_is_off(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS,
                   person={"every_s": 0.5, "count": None, "error": "model failed to load: InvalidProtobuf"})
    assert "person check: model failed to load" in out and r.warns == 1
    r, out = check(edgewatch, capsys, person=None)
    assert "person check off" in out


def test_doctor_says_when_the_person_check_has_no_result_yet(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS,
                   person={"every_s": 0.5, "t": None, "age_s": None, "count": None, "ms_p50": None, "calls": 0, "error": None})
    assert "person check every 0.5 s: waiting for its first result" in out and (r.fails, r.warns) == (0, 0)
```

- [ ] **Step 2: Run them to see them fail**

  Run: `cd iro-autonomy && .venv/Scripts/python -m pytest tests/test_doctor_eyes.py`
  Expected: 3 failures; the strings are missing.

- [ ] **Step 3: Extend `check_perception`**

  After the existing ok line:
  - **The vision line:** when `st.get("settings")` has `score_threshold`, print the info line
    `vision: {detector} at {score_threshold}, faces from {min_face_px} px, {n} OpenCV thread[s], camera {camera_fps} fps[ (capped)], {capped} frames capped`.
  - **The person check:**
    - `person` is `None`: info `person check off`;
    - it has an `error`: `r.warn(f"person check: {error}")`;
    - no result yet (`calls` is 0 or `t` is `None`), which is normal just after startup: info
      `person check every {every_s} s: waiting for its first result`;
    - otherwise ok `person check every {every_s} s: {count} person[s], {ms_p50:.0f} ms per call, last {age_s} s ago`.
      Format a timing only when it is present, so a `None` never raises.
  - **Plurals:** "thread"/"threads" and "person"/"persons" follow the number.
  - **Older edgewatch versions** without these keys print nothing new.

- [ ] **Step 4: Run the suite**

  Run: `cd iro-autonomy && .venv/Scripts/python -m pytest`
  Expected: 114 passed.

- [ ] **Step 5: Stage**

  Run: `git add iro-autonomy/src/iro/doctor.py iro-autonomy/tests/test_doctor_eyes.py`

### Task 9: Laptop measurements (on AC, about 10 minutes)

**Files:**
- Create: `handoff/bench/iro-companion-2026-11-27/realtime_iro.py`
- Create: `handoff/bench/iro-companion-2026-11-27/README.md`, `results.json` and `laya-bench-report.md`

**Interfaces:**
- Consumes:
  - `edgewatch.bench.vision_data.make_clip_640x480(src: Path, dst: Path) -> Path`;
  - `Settings.load(path, overrides, root)`;
  - `EmotionPipeline(settings, source, run_dir).run() -> dict`, whose `frames`, `dropped_frames`, `person_calls` and
    `person_ms` come from Task 4.

- [ ] **Step 1: Run both suites first**

  Run: `.venv/Scripts/python -m pytest`, then `cd iro-autonomy && .venv/Scripts/python -m pytest`.
  Expected:
  - edgewatch: 280 plus the new tests passed, 3 skipped (`test_structure.py:108`: mtcnn, haar and mediapipe);
  - iro-autonomy: 114 passed.

- [ ] **Step 2: Write `realtime_iro.py`**

  It runs with the edgewatch venv's Python from the repo root:
  `python handoff/bench/iro-companion-2026-11-27/realtime_iro.py`.
  - **The clips:** it makes `data/iro_companion/faces_640x480.mp4` from `handoff/assets/faces_test.mp4`, and
    `data/iro_companion/eldercare_640x480.mp4` from `~/Downloads/VisionLearning_Project.mp4` (falling back to
    `handoff/assets/VisionLearning_Project.mp4`), each only if it is missing.
  - **Each run:** for `configs/iro_fer.yaml` and `configs/iro_deepface.yaml`, and each clip:
    - load with the overrides `camera.file_fps=15`, `camera.realtime_files=true`, `camera.drop_late_frames=true` and
      `emotion.describe.vlm=none`;
    - run the pipeline into `runs/<stamp>-iro-companion/<profile>-<clip>/`.
  - **Recorded per run:**
    - frames, dropped and camera frames (frames + dropped);
    - process CPU seconds and wall seconds (psutil); CPU % of one core = CPU ÷ wall × 100; CPU ms per camera frame;
    - the person check's calls and ms p50;
    - before each run: AC or battery and the charge, other CPU load over 3 s, and RAM free.
  - **Output:** `results.json` (the rows, plus Python, onnxruntime, cv2 and numpy versions) and a markdown table printed
    to stdout.

- [ ] **Step 3: Run it on AC**

  First check the power with psutil. On battery, stop and tell the user.
  Expected: four runs in about 5½ minutes, each with dropped 0 (or a few, if other load was high: note it).

- [ ] **Step 4: Run `laya-bench` with the IRO profiles**

  Run: `cd iro-autonomy && .venv/Scripts/python -m iro --set 'decider.edgewatch_dir=".."' laya-bench --video ../handoff/assets/faces_test.mp4`
  Then copy its `report.md` to `handoff/bench/iro-companion-2026-11-27/laya-bench-report.md`.

- [ ] **Step 5: Write the folder's README**

  - Conditions first.
  - The real-time table set against `handoff/bench/vision-bench-2026-11-12/realtime-laptop/`, at 30 fps:
    - 70% / 54% of a core without the check;
    - 80% / 70% with it in the loop's thread, 15 / 67 frames skipped.
  - `laya-bench` against the 2026-11-27 run (Laya p50 787 / 798 ms; the situations it found).
  - Say what these runs can't show (design, section 5). The faces clip plays at its own 15 fps; the eldercare clip
    (30 fps) plays every frame at 15 fps, so slower than life. That is a fair test of per-frame cost, not of content
    timing.

- [ ] **Step 6: Stage**

  Run: `git add handoff/bench/iro-companion-2026-11-27`

### Task 10: Reviews, then fixes

**Files:** whatever the findings touch.

- [ ] **Step 1: A Claude review.** Run a fresh reviewer on `git diff BASE` with superpowers:requesting-code-review, giving
  it the spec and this plan.
- [ ] **Step 2: A Codex review.** Run `/codex:review` on the working tree; Codex's sandbox can read the repo now.
  - Record its verdict and findings word for word in `handoff/codex-review.md`, under a new "Third laptop (2026-11-27)"
    section.
  - That section also records the adversarial reviews of the design and the plan, and the sandbox fix.
- [ ] **Step 3: Triage each finding** with superpowers:receiving-code-review: verify it against the code, then fix it or
  record why not. Every fix gets a test.
- [ ] **Step 4: Run both suites.** Expected: everything passes, with the 3 known skips.
- [ ] **Step 5: Stage the fixes and `handoff/codex-review.md`.**

### Task 11: Handoff (when the user ends the session or asks for it)

**Files:** `handoff/README.md`, `handoff/memory/MEMORY.md`, `handoff/memory/third-laptop.md` (new),
`handoff/memory/iro-robot-autonomy.md` and `prompt.txt`.

- [ ] **Step 1: Update `handoff/README.md`:**
  - "Where things stand (2026-11-27)";
  - known issue 1 marked fixed;
  - "Measured on the third laptop", with the 2026-11-27 numbers and their conditions;
  - the temporary-profile warning;
  - the Codex sandbox fix;
  - "Next steps": the IRO acceptance run (design, section 5), making the installer follow the IRO rules, and the
    benchmarks of YOLO26n-pose and Mirage.
- [ ] **Step 2: Update the memory copies.** Copy this machine's memory notes into `handoff/memory/`, adding
  `third-laptop.md` and updating the index. Update `prompt.txt` for the next session.
- [ ] **Step 3: Commit and push when the user says so.** One commit for Tasks 2-11 on `iro-companion`, or as they choose,
  then `git push origin iro-companion`. Confirm the remote's branch matches HEAD.
