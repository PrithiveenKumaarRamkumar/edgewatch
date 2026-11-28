# IRO companion, first work: the agreed vision settings (design)

**Status:** approved by the user on 2026-11-27, with answer 1a to the open question. They chose the approaches the same
day: answers 2a, 3a, 4a, 5a, 6a and 7a, plus 1b (the work stays in this machine's temporary Windows profile). The
step-by-step plan is written from this document. Building starts only on the user's go-ahead.

## Why

The vision benchmark ended in an agreement: `docs/VISION_BENCH.md`, sections 3, 6 and 7, answers 1a, 2a and 3b. IRO's eyes
should now run what was measured and agreed:

- the face detector: YuNet at score 0.7, with RetinaFace 0.7 as the fallback and MediaPipe dropped for IRO;
- 1 OpenCV thread, faces kept from 34 px, and the camera at 15 fps;
- the person check: YOLOv8n at 320 px, twice a second, in a thread of its own;
- both emotion models kept and switchable as today: FER-Plus by default, deepface with `IRO_EMOTION=deepface`.

The reasons come from IRO's own run (2026-11-13, thermally throttled, no fan):

- YuNet 0.7 + FER-Plus took about half a core at 30 fps.
- IRO sat at its 85 °C limit. 15 fps halves vision's share of the heat.
- Inside the pipeline's thread, the person check made it skip 7–10% of camera frames.

This is also the first step toward the milestone: a stationary companion that notices a person, looks toward them,
responds appropriately and knows when to stay quiet. The person check tells IRO someone is there even when no face is
visible.

## What exists today, and what that means for the change

- **IRO's settings are split in two.** Part of them is in a profile (`configs/emotion_fer.yaml` or `configs/emotion.yaml`),
  picked by `IRO_EMOTION_CONFIG`. The rest is in the `--set` list of `iro-autonomy/systemd/iro-perception.service`:
  - camera 640×480 at 30 fps;
  - detection at 320 px on 2 OpenCV threads;
  - emotions read 8 times a second;
  - voice off;
  - the stream at 10 Hz and 800 px.

  The `--set` list wins over the profile, so editing the profiles alone would change nothing on IRO.
- **Those two profiles are also the laptop's.** `emotion_fer.yaml` runs MediaPipe at 0.5. `emotion.yaml` runs YuNet at 0.9,
  which is deepface's own setting, kept for parity with `DeepFace.analyze`.
- **`python -m iro laya-bench` runs the laptop profiles** without the service's overrides
  (`iro-autonomy/src/iro/laya_bench.py:36`). So it doesn't measure what IRO runs.
- **The person check exists only in the benchmark** (`src/edgewatch/bench/vision_e2e.py`), and there it runs inside the
  pipeline's thread.
- **For a live camera, `camera.fps` is only a request** (`src/edgewatch/camera.py:48-50`). If IRO's Arducam has no 15 fps
  mode at 640×480, the driver keeps 30. The reader drops frames only for video files.
- **IRO's camera would be read as a video file.** The installer picks the camera as a `/dev/v4l/by-id/...-video-index0`
  path (`install_pi.sh:81`). But `OpenCVSource` treats any existing path as a file
  (`camera.py:38`: `is_file = Path(src).exists()`), and that symlink to `/dev/video0` exists. So on IRO:
  - width, height and fps are never requested;
  - frame times would come from the frame index;
  - frames would be paced like a clip.

  The bug predates this work. Codex's review found it on 2026-11-27.
- **`emotion bench`, which `laya-bench` runs, replays clips as fast as it can** (`emotion/bench.py:81`). So it measures
  decisions, not live timing.
- **The installer** (`iro-autonomy/scripts/install_pi.sh`):
  - builds edgewatch's venv on apt's `python3-opencv`, which is 4.10 on trixie and was never measured;
  - installs MediaPipe for FER-Plus;
  - warns "use ... `--set emotion.detector=yunet`". That key alone runs YuNet at MediaPipe's 0.5.
- **Known issue 1** (`handoff/README.md`): `iro-body.service` passes only `--config`. So the decider looks for edgewatch in
  `~/edgewatch`, not in the installer's checkout.

## Goals

1. **Two IRO profiles,** one per emotion model, holding every IRO setting in one place:
   - `configs/iro_fer.yaml`: FER-Plus, the installer's default;
   - `configs/iro_deepface.yaml`: deepface.
2. **The person check in a thread of its own,** published in `/state`.
3. **`camera.fps` honoured for live cameras.**
4. **iro-autonomy runs the IRO profiles everywhere:** the service, the installer and `laya-bench`. Also in iro-autonomy:
   - the installer pins the measured OpenCV, ONNX Runtime and NumPy;
   - it stops installing MediaPipe and apt's OpenCV;
   - its detector advice and the README are corrected;
   - known issue 1 is fixed.
5. **Short laptop measurements on AC,** recorded with their conditions:
   - the IRO profiles in real time at 15 fps, with the person check in its own thread;
   - `laya-bench` with the IRO profiles.

## Non-goals

- **No behaviour change in iro-autonomy.** The reflexes, decider, arbiter and bridge don't read the person check yet
  (answer 6a). Using it comes later, measured with `laya-bench`.
- **The laptop profiles stay as they are:** `configs/emotion.yaml`, `configs/emotion_fer.yaml`, the fall profile and the
  measured numbers in their docs.
- **The vision benchmark's code and results stay untouched.** They record what was measured, and benchmark work belongs on
  `iro-vision-bench`.
  - One exception, the user's answer 1a (see "Open question, answered"): the benchmark test that ties `IRO_SETTINGS` to
    the service's `--set` list is frozen on `iro-vision-bench`, pushed and merged into `iro-companion` before the unit
    changes.
  - `docs/VISION_BENCH.md` stays unchanged as the benchmark's record. The adoption is recorded in `handoff/README.md` and
    the emotion docs instead.
- **Nothing on IRO:** no install, no copy, no camera opened, no run. That is a separate step. It needs the user's OK, this
  machine's SSH key authorized on IRO, and ideally the 27 W supply.
- **`install_pi.sh` is not yet made to follow the user's IRO rules.** It installs `iro` into `~/robot-venv`, drives `~/pi`,
  expects `~/edgewatch` and adds systemd units. That gets its own step, before anything is installed on IRO.
- **No Ultralytics or Cactus models.** Both need benchmarking first (the scans of 2026-11-27).
- **No detection-rate limiter.** The user chose `camera.fps=15` instead.

## Anti-goals (each would be a failure even if everything else works)

- The face loop waits on the person check.
- IRO's settings drift apart between the service, the installer, `laya-bench` and the tests.
- The laptop's emotion profiles behave differently afterwards.
- The webcam or a microphone is opened, the arbiter's safety defaults change, or the API leaves 127.0.0.1.

## Constraints

- **Python and packages:**
  - Python 3.11 or later: the laptop has 3.14.10, IRO 3.13.5.
  - edgewatch's stack is the one measured on IRO: onnxruntime 1.31.1, opencv-python-headless 5.0.0.93, numpy 2.5.4
    (`handoff/bench/vision-bench-2026-11-12/pi-setup-2026-11-13/pip-freeze.txt`).
  - iro-autonomy stays standard-library only.
- **Tests** need no camera, microphone or hardware. A test that needs a model file skips when the file is missing.
- **The config loader** follows a single `base:` chain (`src/edgewatch/config.py:55`).
- **Line endings are LF.**
- **This laptop blocks unsigned `.exe` files,** so everything runs as `python -m`.
- **Commits:** commit or push only when the user asks. Work on `iro-companion`, in place, without a worktree, because the
  venvs and `data/` are git-ignored, a worktree would need its own 3.26 GB Git LFS checkout of `models/`, and long
  paths are off. The checkout lives in a temporary Windows profile that sign-out
  deletes, so push before any sign-out (answer 1b).

## Approaches considered (the user chose on 2026-11-27)

The approaches below are numbered 1-6, but the user's answers (line 4) use the question numbers 1-7. Question 1 was
this machine's temporary profile, so approach N is question N+1.

1. **Where IRO's settings live.** Chosen: a.
   - a. Two IRO profiles, used by the service, the installer and `laya-bench`. The laptop profiles are untouched.
   - b. Edit the shared profiles. That changes laptop runs too, including deepface's YuNet 0.9 parity setting.
   - c. More `--set` keys in the unit. The smallest diff, but the settings stay a command line that `laya-bench` and the
     tests never see.
2. **Making 15 fps real.** Chosen: a.
   - a. A frame-rate cap for live cameras that drops extra frames before decoding them.
   - b. Trust the camera's own 15 fps mode. Checking it means reading IRO's camera modes.
3. **IRO's OpenCV.** Chosen: a.
   - a. pip's opencv-python-headless 5.0.0.93 with onnxruntime 1.31.1 and numpy 2.5.4, pinned in the installer, as measured
     on IRO.
   - b. apt's python3-opencv 4.10. Never measured; it needs a detector rerun on IRO.
4. **Known issue 1.** Chosen: a.
   - a. Fix it in the same pass, since it is in the same files.
   - b. Leave it for later.
5. **The person check's output.** Chosen: a.
   - a. `/state` only.
   - b. Also iro's world state now.
6. **Codex.** Chosen: turn on Codex's own Windows sandbox. Done on 2026-11-27 (see "Review").

## Design

### 1. The IRO profiles

**`configs/iro_deepface.yaml`** builds on `emotion.yaml` and holds all of IRO's settings:

| Group | Settings |
|---|---|
| `camera` | width 640, height 480, fps 15, `enforce_fps: true` |
| `emotion` | detector `yunet`, `score_threshold: 0.7`, `detect_max_side: 320`, `opencv_threads: 1`, `min_face_px: 34`, `classify_fps: 8` |
| `emotion.person_check` | enabled, model `models/yolo/yolov8n_320.onnx`, `every_s: 0.5`, `threads: 1`, `score_threshold: 0.45` (OrtDetector's default, as the benchmark ran it) |
| other | `incident.voice.enabled: false`; stream at 10 fps and 800 px |

The API stays on 127.0.0.1:8765, inherited from `emotion.yaml`.

**`configs/iro_fer.yaml`** builds on `iro_deepface.yaml` and changes only the classifier: `backend: ferplus` and
`ferplus_model: models/emotion/ferplus_pd.onnx`. So the IRO settings exist only once. The test below, not the chain, is what
guarantees the two profiles agree.

**A test** loads both profiles through `Settings.load` and checks:
- every agreed key;
- that the two profiles differ only in the classifier keys;
- that the laptop profiles still read MediaPipe 0.5 and YuNet 0.9.

**The RetinaFace fallback** is documented in a comment: `--set emotion.detector=retinaface --set emotion.detector_threads=1`.
The score stays 0.7.

### 2. The person check (edgewatch)

- **A new `PersonCheck` class in `src/edgewatch/emotion/person.py`.** It copies the structure view's worker pattern
  (`src/edgewatch/emotion/structure.py:217-340`: a condition variable, the newest frame, a timed wait, `close()`).
  - **The main loop never waits.** Its `step()` hands over the newest frame by reference, without copying, and returns at
    once.
  - **Timing follows frame time, not wall time.** A frame is due when its time `t` is at least `every_s` past the last due
    frame. For a live camera, frame time is monotonic seconds. So the check runs twice a second on IRO, and twice per
    second of clip in a replay at any speed. That matches how the benchmark timed it.
  - The worker runs edgewatch's `OrtDetector` on the due frame: person class only, `threads` intra-op threads, spinning off.
  - **Nothing queues.** A due frame that arrives while a check runs replaces the one waiting.
  - **Failures stay inside the worker.** The model is loaded in the worker thread, not in the pipeline's constructor.
    - If loading fails (a missing file, a Git LFS pointer, a truncated copy), the check turns itself off and records the
      error. The face loop is never affected.
    - If one call fails, the error is recorded and the last result is cleared, so `/state` never shows stale persons as
      current. The next due frame tries again.
  - **It keeps the last result:**
    - the frame time it checked;
    - the person count;
    - each box as fractions of the frame (x, y, w, h), with its score;
    - the per-call times, for a p50.
  - **Any error is put in `/state` as text and printed once.** The eyes keep running.
- **`EmotionPipeline` changes:**
  - It creates the check when `emotion.person_check.enabled` is set.
  - Each `step()` submits the frame before face detection.
  - `run()`'s `finally` closes the check.
  - `state()` gains `"person"`, which is `null` when the check is off. It holds: enabled, the last result and its age, the
    ms p50, the call count and any error.
  - `summary()` and `perf.jsonl` gain the person-check timings.
- **`/state` "settings" also reports the vision settings that took effect:** the detector's score threshold,
  `min_face_px`, `opencv_threads` and the requested camera fps. That lets `iro doctor` show them.
- **Tests:**
  - with a fake detector passed in through the constructor:
    - the frame-time cadence;
    - newest-frame use and no queueing;
    - a call that raises, which records the error and clears the result;
    - `close()` and `state()`;
  - the pipeline on a short synthetic clip with the check on and off;
  - the pipeline with the model path pointing at a present but invalid file (a Git LFS pointer): it starts, it reads
    faces, and `/state` shows the error;
  - a real-model test that skips when `models/yolo/yolov8n_320.onnx` is missing.

### 3. The live-camera frame cap (`src/edgewatch/camera.py`)

- **First, fix how sources are classified.** A source is a video file only if it is a regular file (`Path.is_file()`,
  which follows symlinks). Everything else is live: camera indices, device paths (including `/dev/v4l/by-id/...`
  symlinks to a character device) and stream URLs.
  - Effect: IRO's camera gets the 640×480 and fps requests, monotonic frame times and the cap.
  - Camera indices, as on the laptop, and video files behave exactly as before.
- **A new key, `camera.enforce_fps`.** It defaults to false, so every existing profile behaves as before. The IRO profiles
  set it to true.
- **It applies to live sources only.** A frame that arrives sooner than 1/fps after the last delivered one, give or take a
  small tolerance, is taken with `cap.grab()`. It is never decoded, and it is dropped.
  - These frames are counted apart from `dropped` (which counts late frames) and reported as `"capped"`.
  - Files keep their current behaviour.
- **Tests** go through `open_camera` with the installer's source form (a `/dev/v4l/by-id/...` path) and a fake capture
  backend that ignores the requested fps:
  - the path is classified as live, and width, height and fps are requested;
  - 30 fps arrivals with the cap at 15 give about half the frames;
  - 15 fps arrivals lose none;
  - files are untouched;
  - with the key unset, nothing changes.

### 4. iro-autonomy

- **`systemd/iro-perception.service`:**
  - Its ExecStart becomes `… --config ${IRO_EMOTION_CONFIG} emotion run --source ${IRO_CAMERA}`, with no `--set` keys.
  - Its comments name the IRO profiles.
- **`systemd/iro-body.service` (known issue 1):**
  - Its ExecStart gains `--set 'decider.edgewatch_dir="@EDGEWATCH@"'`.
  - The installer already renders `@EDGEWATCH@` into every unit.
- **`scripts/install_pi.sh`:**
  - `IRO_EMOTION=fer` maps to `configs/iro_fer.yaml`, the default, and `deepface` maps to `configs/iro_deepface.yaml`.
  - apt installs `python3-venv` only, no longer `python3-opencv`.
  - pip installs `edgewatch[local]` with `opencv-python-headless==5.0.0.93`, `onnxruntime==1.31.1` and `numpy==2.5.4`.
  - No MediaPipe, and none of the four extra packages it needs. The `--set emotion.detector=yunet` advice goes.
  - **An existing `iro.env` must name an IRO profile before the installer changes anything.**
    - If `IRO_EMOTION_CONFIG` still names `configs/emotion_fer.yaml` or `configs/emotion.yaml`, the installer stops before
      its first step. It prints the one-line fix, `configs/iro_fer.yaml` or `configs/iro_deepface.yaml`, which keeps the
      classifier chosen.
    - It does the same for any other value that isn't an IRO profile.
    - It keeps its contract of never overwriting an existing config. Without the guard, a re-run would run a laptop
      profile on IRO, with voice on and the heavier settings.
    - The check lives in a small helper that a test runs with bash against both legacy values, an IRO value and a custom
      value.
  - **One profile decides everything.** The installer resolves the profile before it installs anything:
    - the IRO profile `iro.env` names, if it names one;
    - otherwise the one `IRO_EMOTION` picks, `fer` by default.

    It stops if `IRO_EMOTION` is given and contradicts `iro.env`. That one profile decides the model downloads, the model
    check, `emotion verify` and the `iro.env` line. So a re-run of a deepface install stays deepface.
  - **It checks the model files** for being missing or a Git LFS pointer (a short text file that begins
    `version https://git-lfs`). The person model only warns, since its worker runs without it.
    - The face pipeline's own models stop the install before any unit is written:
      - `models/emotion/face_detection_yunet_2023mar.onnx`;
      - `models/emotion/ferplus_pd.onnx` (for `fer`) or `models/emotion/facial_expression_model_weights.onnx` (for
        `deepface`).
    - The person model, `models/yolo/yolov8n_320.onnx`, only warns.
    - The message says to copy the files from the laptop, since IRO has no git and models/ comes through Git LFS.
  - **Then `python -m edgewatch --config <profile> emotion verify`** loads the face detector and the emotion model and
    runs each once on a blank frame, so a corrupt copy also stops the install. This is a new, small edgewatch action.
  - A FER install made earlier keeps its unused MediaPipe; nothing removes it.
- **`src/iro/laya_bench.py`** uses the IRO profiles, and the `laya-bench` help in `src/iro/__main__.py` says so.
- **`src/iro/doctor.py`:** its eyes section prints the vision settings and the person check's state, read from `/state`.
  Just after startup, before the first result, it says the check is "waiting for its first result".
- **`README.md`:** the emotion section, the install section and the MediaPipe/YuNet advice under "Not verified yet" are
  rewritten for the IRO profiles.
- **Tests:**
  - **the units:** `iro-body.service` passes `decider.edgewatch_dir`, and `iro-perception.service` has no `--set` that
    would mask the profile;
  - **`laya-bench`:** its profiles exist in the edgewatch checkout around it (the test skips when there is none);
  - **`install_pi.sh`:** it passes `bash -n`; it names the IRO profiles and the pins; and its `iro.env` guard is run
    against the four cases above;
  - **`iro doctor`:** it prints the new lines, against a stub `/state`.

### 5. Measurements (laptop, on AC, about 10 minutes, once the code passes its tests)

- **The clips:** make the benchmark's two 640×480 clips locally with `make_clip_640x480`. The faces clip comes from
  `handoff/assets/faces_test.mp4`, the eldercare clip from `~/Downloads/VisionLearning_Project.mp4`. This needs no download,
  and the benchmark's prepare phase is not run.
- **Real time:**
  - each IRO profile plays both clips at 15 fps (`camera.file_fps=15`, real time, late frames dropped), with the person
    check on;
  - recorded: CPU share of a core, CPU ms per camera frame, frames processed and skipped, and the person check's calls and
    ms p50;
  - with the conditions: power, plan, and the other load before each row.
- **What these are compared with:** the benchmark's laptop rows at 30 fps (`realtime-laptop/`), for YuNet 0.7 + FER-Plus on
  1 thread:
  - without the check: 70% / 54% of a core (faces / eldercare);
  - with the check in the loop's thread: 80% / 70%, with 15 / 67 frames skipped.
- **`laya-bench`** runs with the IRO profiles on `faces_test.mp4`. It is compared with the 2026-11-27 run: Laya p50
  787 / 798 ms; deepface arrived 2, sad 1, angry 1; FER arrived 2, watching 1.
- **Results go to `handoff/bench/iro-companion-2026-11-27/`:** a README with the conditions, the script and the numbers.
- **What these runs can and can't show:**
  - `laya-bench` replays as fast as it can. It shows what Laya decides on the IRO profiles' emotion states, not live
    timing.
  - The real-time runs play files. They show CPU cost and skipped frames at 15 fps with the check in its own thread.
  - Files bypass the camera cap; the unit tests cover the cap.
  - None of these runs reproduces IRO's capture, its shared CPU load or its throttling.
- **A later IRO acceptance run.** It is not part of this work, and it needs the user's OK, the SSH key and ideally the
  27 W supply and a fan.
  - IRO runs the service as installed, with iro-body and Laya running, for 30 minutes.
  - It logs the clock, the temperature and the throttle flags.
  - Pass criteria, proposed:
    - delivered fps 15 ± 10%, with capped frames counted if the camera gives 30;
    - frame age (`/state` wall time minus frame time) p95 under 0.2 s;
    - person-result age at most 1.0 s;
    - no frames skipped because of the person check;
    - perception's peak memory and its CPU share recorded.

### 6. Docs and handoff

- **`docs/EMOTION.md` and `docs/EMOTION_FER.md`:** a short "On IRO" note pointing to the IRO profiles.
- **`docs/VISION_BENCH.md` is left alone.** The adoption of its section 6 is recorded in `handoff/README.md`.
- **When the user ends the session:**
  - `handoff/README.md` gets the state, the known-issue-1 fix, this third machine with its numbers, and the temporary-profile
    warning;
  - `handoff/memory/` gets this machine's note.

### Review

- **A fresh Claude reviewer** reads the whole diff.
- **Codex can read the repo now.** Its Windows sandbox was turned on on 2026-11-27 (`~/.codex/config.toml`,
  `[windows] sandbox = "unelevated"`), and read-only commands ran: `git status`, `git log` and README.md.
  - `/codex:adversarial-review` runs on this design and on the plan, before the user approves them.
  - `/codex:review` runs on the finished code.
- **Codex's adversarial review of this design (2026-11-27).** It read the repository and returned "needs-attention" with
  four findings. Claude checked each against the code, and all four are folded in above:
  - [high] IRO's by-id camera path is read as a file, so it bypasses the cap. Now fixed by the source classification.
  - [high] A re-run installer with an old `iro.env` would run a laptop profile with voice on. Now handled by the guard.
  - [high] An invalid model file would stop the pipeline from starting. Now caught inside the worker.
  - [medium] The measurements can't show live timing. Now stated, with a later IRO acceptance run.
- **Codex's adversarial review of the plan (2026-11-27).** It returned "needs-attention" with six findings. Claude checked
  each, and the plan and this design now cover all six:
  - the `iro.env` guard runs before the installer changes anything;
  - one profile decides the downloads, the model check and the service;
  - a missing or pointer face model stops the install, followed by `emotion verify`;
  - the camera cap also keeps a minimum gap since its last delivery, so two buffered frames can't go out at once;
  - the doctor reports a person check that is still waiting for its first result;
  - the shutdown test proves a bounded join.

## Open question, answered: 1a (2026-11-27)

**The benchmark test that ties its settings to the service.** `tests/test_vision_e2e.py:109-113` checks that the
benchmark's `IRO_SETTINGS` (`src/edgewatch/bench/vision_e2e.py:18-22`: camera 30 fps, 2 OpenCV threads) equal the
`--set` list of `iro-perception.service`. Emptying that list (section 4) breaks the test. The fresh builder check found
this on 2026-11-27.

- a. Freeze it. The test checks `IRO_SETTINGS` against the 2026-11-13 list, as the record of what was measured.
  `vision_e2e.py` is untouched, so a rerun on IRO with a fan stays comparable with 2026-11-13. This counts as benchmark
  work: commit it on `iro-vision-bench`, push, then merge into `iro-companion` and push, before the unit changes. That is
  the user's standing rule. (Claude's recommendation)
- b. The same freeze, directly on `iro-companion`.
- c. Point `IRO_SETTINGS` at the IRO profiles, so a rerun measures today's settings. That changes benchmark code, and the
  rerun no longer compares with 2026-11-13.

## Calls Claude made (check them while reading)

- **Profiles:** `iro_fer.yaml` builds on `iro_deepface.yaml`, so IRO's settings live in one file. A test checks that the
  two agree.
- **Person check:**
  - timed by frame time;
  - its model loads in its own thread, and errors stay there;
  - a failed call clears the last result;
  - a person needs a score of 0.45, OrtDetector's default and what the benchmark used.
- **Camera:**
  - only regular files count as files;
  - the new key `camera.enforce_fps` is off by default;
  - capped frames are counted apart from late ones.
- **Installer:**
  - it stops, rather than editing, when `iro.env` still names a laptop profile, so it never overwrites a config;
  - it warns about Git LFS pointer files;
  - it pins numpy 2.5.4 along with OpenCV and ONNX Runtime.
- **Reporting:** `/state` "settings" reports the vision settings that took effect, and `iro doctor` prints them along with
  the person check.
- **Where the work happens:** in place on `iro-companion`, with no worktree.
- **The IRO acceptance criteria** in section 5 are proposals.

## Left to the builder

- internal names, where helpers live, and test file names;
- the exact `/state` field names, within the shape above;
- the frame cap's tolerance (start from about a quarter of a frame period);
- whether the person-check worker waits on a condition variable or an event.
