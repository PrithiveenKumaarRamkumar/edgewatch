# Handoff: IRO on edgewatch, state as of 2026-11-30

**Latest update, 2026-11-30:** IRO's bring-up ran on the robot. edgewatch saw through IRO's own camera, with the
dashboard on the laptop. Step D, the body with Laya, passed its short acceptance run. See "Where things stand
(2026-11-30)".

**The update before that, 2026-11-29,** on the third laptop: IRO's bring-up (next steps A-D) was designed, built and reviewed
on the laptop, ready to run on IRO. See "Where things stand (2026-11-29)".

**The update before that, 2026-11-27:** iro-companion's first work was designed, built, reviewed, measured and pushed.
See "Where things stand (2026-11-27)".

First written on 2026-11-09, at the end of the Claude Code sessions on the first laptop. Updated on
2026-11-11 and 2026-11-12, at the end of the sessions on the second laptop, where the vision benchmark
was built and run. Updated again on 2026-11-13, when the user connected IRO and made this branch, and on
2026-11-14, when they settled the benchmark's last question, published its RPi 5 dashboard and had the
models put in git (Git LFS). All
three laptops were Surface Laptop 3s running Windows 11, and none should be assumed available. Everything
needed from them is in this branch, `iro-companion`, or named below with how to get it again.

Read in this order:
1. this file;
2. [`../iro-robot/README.md`](../iro-robot/README.md): IRO's own software (untouched copies of the
   robot's `~/pi` and `~/pi2`), how to reach IRO, and the user's rules there;
3. [`../HANDOFF.md`](../HANDOFF.md): edgewatch itself (the fall pipeline, Laya, the emotion profile,
   measured numbers, the first laptop's restrictions);
4. [`../iro-autonomy/README.md`](../iro-autonomy/README.md): the robot side (process map, arbiter,
   decider, install on the Pi, verified vs not);
5. the two `CLAUDE.md` files (repo root and `iro-autonomy/`);
6. **the vision benchmark's results and recommendation,
   [`../docs/VISION_BENCH.md`](../docs/VISION_BENCH.md)**, with the user's answers in its section 7;
7. the vision-benchmark design,
   [`../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`](../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md),
   its plan,
   [`../docs/superpowers/plans/2026-11-11-iro-vision-benchmark.md`](../docs/superpowers/plans/2026-11-11-iro-vision-benchmark.md),
   and the user's own words behind it,
   [`requests/2026-11-10-vision-benchmark-and-roadmap.md`](requests/2026-11-10-vision-benchmark-and-roadmap.md),
   and what they asked when IRO was connected,
   [`requests/2026-11-13-iro-connected.md`](requests/2026-11-13-iro-connected.md), and on 2026-11-14,
   [`requests/2026-11-14-dashboard-and-question-3.md`](requests/2026-11-14-dashboard-and-question-3.md);
8. [`vision-bench-rulings.md`](vision-bench-rulings.md): every decision Claude took on the user's behalf
   while building and running it;
9. [`codex-review.md`](codex-review.md) and the notes in [`memory/`](memory/);
10. iro-companion's first work (2026-11-27):
    - its design,
      [`../docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md`](../docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md);
    - its plan,
      [`../docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md`](../docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md);
    - the decisions Claude took while building it, and the minors still open,
      [`iro-companion-rulings.md`](iro-companion-rulings.md);
    - its laptop measurements, [`bench/iro-companion-2026-11-27/`](bench/iro-companion-2026-11-27/README.md);
    - the user's words, [`requests/2026-11-27-third-machine.md`](requests/2026-11-27-third-machine.md);
11. [`research/2026-11-27-cactus-mirage-and-ultralytics.md`](research/2026-11-27-cactus-mirage-and-ultralytics.md):
    whether Cactus Mirage and Ultralytics fit IRO. These are scans, not measurements.
12. IRO's bring-up (2026-11-29):
    - the user's words, [`requests/2026-11-29-iro-bringup.md`](requests/2026-11-29-iro-bringup.md);
    - the design, decisions D1-D21 with the options considered,
      [`../docs/superpowers/specs/2026-11-29-iro-bringup-design.md`](../docs/superpowers/specs/2026-11-29-iro-bringup-design.md);
    - the plan, [`../docs/superpowers/plans/2026-11-29-iro-bringup.md`](../docs/superpowers/plans/2026-11-29-iro-bringup.md);
    - the decisions taken while building and running it, and the minors still open,
      [`iro-bringup-rulings.md`](iro-bringup-rulings.md);
    - the exact steps on IRO, with the one stop, [`iro-bringup-runbook.md`](iro-bringup-runbook.md);
    - the results on IRO (2026-11-30), [`bench/iro-bringup-2026-11-30/README.md`](bench/iro-bringup-2026-11-30/README.md).

## Where things stand (2026-11-30)

**IRO runs its eyes and body on the robot** (`bench/iro-bringup-2026-11-30/README.md`). The runbook ran from the
user's key paste to the results, with the one stop at step 9 ("6.a": all of it). The decisions are in
`iro-bringup-rulings.md`, "On IRO", rulings 20-26.

**On IRO now:**
- **Code and venvs:** git is set up in `~/pi_prithiveen/edgewatch`, as a sparse checkout without `models/`, with the
  models copied in and sha256-checked. It is fed from the laptop with `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`.
  `~/pi_prithiveen/.venv` and edgewatch's venv were built by `install_pi.sh`.
- **Config:** `~/.config/iro/` holds the secret and `iro.env` (the Arducam's by-id path, `iro_fer`).
- **Units:** `iro-perception` and `iro-body` are installed, disabled at boot, and stopped.
- **Untouched:** `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv`, the firmware and the services.
- **Verified:** `iro-robot/pi/` matched IRO's `~/pi` sha256 for sha256, all 228 files, before any change on IRO.

**Fixed on IRO:**
- **The head power:** `~/pi`'s Director takes a change, not a percent.
- **The camera format:** the Arducam gives 640x480 only as MJPG. Without it, it fell back to 1280x720 YUYV at
  10 fps, so the IRO profiles ask for MJPG.
- **The camera's mode is read back** into the journal, `/state` and the reports.
- **The head lift:** the camera sits on the head, which rests tucked inside the shell. Before a camera-only run it is
  lifted to 90 %, and it is tucked back in afterwards.

**Measured on IRO,** with no cooler, on the phone charger, in a lab lit by lamps:

| Run | Result | fps | Frame age p95 | Person age max | Lost | Peak temperature | CPU (share of a core) |
|---|---|---|---|---|---|---|---|
| Demo, edgewatch alone, 180 s | PASS | 15.00 | 0.080 s | 0.62 s | 0 | 72.7 °C | 48% |
| Step D, with the body and Laya, 120 s | PASS | 15.00 | 0.101 s | 0.66 s | 0 | 80.4 °C (soft limit reached) | 51% edgewatch, 15% body |
| Demo, second run, 180 s | PASS | 15.00 | 0.081 s | 0.62 s | 0 | 74.3 °C | 48% |
| Step D, second run, 120 s | PASS | 15.00 | 0.087 s | 0.63 s | 0 | 83.2 °C (soft limit reached) | 52% edgewatch, 15% body |

- Laya on IRO takes about 0.9 s per decision. In step D it was mostly unsure (25-43 %), so the reflex table chose most
  scenes: `hello` four times, `surprised` once.
- **The 30-minute acceptance run waits for the cooler.**

**Tests:** edgewatch 328 passed, 3 skipped; iro-autonomy 365 passed, 2 skipped.

**Codex's adversarial review** of the whole bring-up ran after the runs, on 2026-11-30. Its verdict was
needs-attention, with 6 findings (5 high, 1 medium), recorded verbatim in `codex-review.md`, "Third laptop
(2026-11-30)". **None is fixed yet:**
1. the services start even when the backstop timer couldn't be armed;
2. the installer overwrites existing units in place;
3. edgewatch's `.venv` could be a symlink into `~/robot-venv`;
4. `iro_send.py` doesn't check symlinks on IRO's side;
5. two senders share one `.part`;
6. step D can pass without proof that the body stayed up.

Handle them first, before anything is installed on IRO or run there again.

**IRO as left, at the end of 2026-11-30**, when the user unplugged:
- both units stopped and disabled at boot, with no timers left;
- no iro or edgewatch process running, and the serial ports and the camera free;
- the head tucked back into the shell;
- the checkout clean at the last pushed commit, and 17 GB of disk free.

Everything on IRO is listed in `../iro-robot/README.md`, "What the bring-up added on IRO". The throttle flag
`0x80000` (the soft limit has occurred) clears at IRO's next boot.

## Where things stood (2026-11-29)

**IRO's bring-up is ready on the laptop; it runs on IRO next** (`iro-bringup-runbook.md`). On 2026-11-29 the user
approved next steps A-D. They asked Claude to decide by recommendation, with no approval stops, and to document every
choice with its alternatives (`requests/2026-11-29-iro-bringup.md`).
- **Decisions:** D1-D21 in the design.
- **Taken while building:** `iro-bringup-rulings.md`.

**The user's rules, as of 2026-11-29:**
- git may be set up on IRO, fed from the laptop, and commits are still made only on the laptop;
- IRO's camera may be opened for step C;
- Claude stops and tells the user before edgewatch runs on IRO's camera;
- the mics still need the user's OK;
- runs stay short until IRO has a cooler;
- every agent runs on Opus 5.5;
- Codex's adversarial review is used wherever necessary, and the user types it.

**Done on the laptop (commits `16148e0`..`bf47c1b`, then the final review's fixes `256626a`, `2f3eba4` and the
last runbook edits):**
- **`iro-robot/pi/`:** an untouched backup of IRO's `~/pi`, a tree copy of `pi_prithiveen/` at `5d296f5`. It is
  checked against IRO with sha256 before anything changes there.
- **`install_pi.sh` follows the IRO rules:**
  - `PI_DIR=~/pi_prithiveen`, its own venv `~/pi_prithiveen/.venv`, and the edgewatch checkout
    `~/pi_prithiveen/edgewatch`. The venv is made like `~/robot-venv`: system site packages, plus `~/robot-venv`'s
    own packages, read without changing it.
  - It refuses `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv` and anything inside them, including `~` and relative
    forms and symlinks.
  - It runs no `sudo`.
  - The mics stay off unless `IRO_MICS=1`, and `speech.enabled` now defaults to false in `iro.toml` and in the code.
  - The agent stays off unless `IRO_AGENT=1`.
  - Laya's files are checked, not converted on the Pi.
  - It prints an exact uninstall list.
- **edgewatch's `/state`** gains `frame_wall` and `late`:
  - `frame_wall` is the wall time the frame the state describes was read from the camera. A frame that waited in the
    camera's V4L2 buffer is older than that;
  - `late` counts live frames that arrive more than 1.5 camera periods after the previous one.
- **`python -m iro acceptance`:** short timed runs.
  - It refuses to start when IRO is hot, when its temperature can't be read, or while another `iro acceptance` runs.
  - The guard stops the units at 85 °C, and a backstop timer stops them even if the tool dies. A backstop left by an
    earlier run that has ended is dealt with first: its units are stopped, then it is cancelled.
  - Every stop is checked.
  - Per-unit cgroup totals include Laya, and the report records the conditions.
- **`iro-autonomy/scripts/iro_send.py`:** resumable, sha256-checked copies to IRO, and the list of IRO's models
  (about 0.8 GB). It refuses Git Bash-rewritten, scp-style and protected remote paths, and a model that is still a Git
  LFS pointer. It retries stalls.
- **Git on IRO:** a sparse clone that leaves `models/` out, with `sparse.expectFilesOutsideOfPatterns` set so that
  pushes still work once the real models are copied in (runbook, step 4).
- **This laptop's SSH key for IRO,** `~/.ssh/iro_ed25519`, fingerprint `SHA256:EckT4//+LqvOH7r9v4MAcUDZqcEnyH7ye1ko7/XRITc`.
  It waits for the user to authorize it through Pi Connect (runbook, step 0).

**Tests,** after the final review's fixes: edgewatch 319 passed, 3 skipped; iro-autonomy 362 passed, 2 skipped. The
skips are:
- edgewatch's mtcnn, haar and mediapipe structure checks;
- the two Linux-only symlink and SIGHUP tests.

**Reviews:**
- each task had a task review, fix rounds and scoped re-reviews. The installer, the acceptance tool and the copy
  helper were reviewed on Opus;
- a final whole-branch review on Opus, then one fix wave for all its findings (1 Critical, 2 Important, 12 Minor;
  `iro-bringup-rulings.md`, rulings 17 and 18).

The user was given the `/codex:adversarial-review` line to run.

**Next, on IRO, by the runbook:**
1. connect;
2. survey;
3. check the backup;
4. git;
5. the models;
6. install;
7. `iro doctor`;
8. the camera's modes;
9. **stop and tell the user;**
10. the demo with the dashboard;
11. a short acceptance run;
12. the results.

## Where things stood (2026-11-27)

**Run from this branch, `iro-companion`.** The last session stopped here on 2026-11-27, on a third Surface Laptop 3.
iro-companion's first work is done and pushed: the agreed vision settings (`docs/VISION_BENCH.md`, sections 6 and 7)
are adopted. Section 6 planned them for the laptop profiles; the user's answer 2a put them in two new IRO profiles
instead. The work is in commits `3e92563` (the code) and `45c5571` (the measurements), after Task 1's merge `0e59785`.

- **The two IRO profiles,** `configs/iro_fer.yaml` (the default) and `configs/iro_deepface.yaml`, hold every IRO
  setting:
  - YuNet 0.7 at 320 px, with RetinaFace 0.7 as the documented fallback;
  - 1 OpenCV thread and faces from 34 px;
  - the camera at 640×480 and 15 fps, with `camera.enforce_fps`;
  - the person check;
  - voice off.

  The service, the installer and `laya-bench` all use them. The laptop profiles (`emotion.yaml`, `emotion_fer.yaml`)
  are unchanged.
- **edgewatch:**
  - **Camera sources are classified correctly.** A `/dev/v4l/by-id` path is now a camera. Before this, IRO's camera
    would have been read as a video file.
  - **`camera.enforce_fps`** caps a live camera that ignores the requested rate, and reports the capped rate
    (not a measured one), so `emotion record` writes the right fps.
  - **The person check** (YOLOv8n 320, every 0.5 s of frame time, 1 thread) runs in a thread of its own and is
    published in `/state`. A bad model turns it off without touching the face loop.
  - **`python -m edgewatch --config <profile> emotion verify`** loads a profile's two face models once.
- **iro-autonomy:**
  - **The units:** `iro-perception.service` passes no `--set`. `iro-body.service` passes `decider.edgewatch_dir`,
    which fixes known issue 1.
  - **`install_pi.sh`:**
    - it stops on an old laptop-profile `iro.env` before changing anything, and resolves one profile for everything;
    - it pins OpenCV 5.0.0.93, onnxruntime 1.31.1 and numpy 2.5.4, with no MediaPipe and no apt OpenCV, which
      resolves known issue 5;
    - it stops on missing, empty or Git LFS pointer face models, and it is now executable.
  - **`iro doctor`** shows the vision settings and the person check, and warns when the check goes stale.
- **Reviews:**
  - one task review per task;
  - Codex's adversarial reviews of the design (4 findings) and of the plan (6 findings), all folded in;
  - a final whole-branch review on Opus, and `/codex:review` (5 findings);
  - one fix wave of 22 items, and its re-review.

  See `codex-review.md`, "Third laptop", and `iro-companion-rulings.md`.
- **Tests on `45c5571`:** edgewatch 316 passed, 3 skipped (the mtcnn, haar and mediapipe structure checks);
  iro-autonomy 126 passed.
- **Measured on the laptop** (`bench/iro-companion-2026-11-27/`; on AC, 640×480 clips at 15 fps, 0 frames dropped):

  | Profile | faces clip | eldercare clip |
  |---|---|---|
  | `iro_fer` | 57.1% of a core | 41.5% |
  | `iro_deepface` | 50.7% | 40.3% |

  The person check's p50 was 52-72 ms per call, in its own thread. These are the laptop's numbers: IRO's capture, its
  shared load and its throttling are not in them.
- **This machine** was signed in with a temporary Windows profile (`memory/third-laptop.md`). Sign-out deletes
  everything in it, so everything the next session needs was pushed. Codex's Windows sandbox was turned on there
  (`[windows] sandbox = "unelevated"` in `~/.codex/config.toml`), so Codex can now read the repo.
- **Researched, not adopted:**
  - Cactus Mirage, as optional scene facts off the reaction path;
  - Ultralytics, where YOLO26n-pose as the person check is the promising piece.

  The details are in `research/2026-11-27-cactus-mirage-and-ultralytics.md`.
- **Nothing was done on IRO.** Installing there is its own step ("Next steps").

## Where things stood (2026-11-14)

On 2026-11-14 the vision benchmark was finished and agreed. The next step was this branch's first work, adopting the
agreed vision settings, and that was done on 2026-11-27 (above).

- **The models are in git (2026-11-14), through Git LFS,** on this branch and `iro-vision-bench`: all of
  `models/`, 46 files and 3.26 GB (the benchmark's emotion and face models, including the fine-tuned C5
  and C6, Laya's fp32 and int8 graphs, the LFM2.5-VL VLM and the YOLOv8n files). The user asked for this
  so a new machine needn't rebuild them; that took about 3 h of training, plus conversions and downloads.
  - **Install Git LFS before cloning** (`git lfs install`), and the clone brings them. If `models/` holds
    small text pointer files instead, run `git lfs pull`.
  - **GitHub Free includes 10 GiB of LFS storage and 10 GiB of LFS downloads a month.** A full download
    of `models/` uses about a third of that month's downloads. `GIT_LFS_SKIP_SMUDGE=1` skips them;
    `git lfs pull --include "models/emotion/**"` fetches part.
  - **Older branches don't track `models/`.** Switching to one removes it from the working tree, and
    switching back restores it from the local LFS store.
  - **Checked with them in place:** the edgewatch suite gave 280 passed, 3 skipped on this branch
    (2026-11-14, on battery, in 284 s). The skips are the mtcnn, haar and mediapipe model checks, as
    before.
  - `data/` and `runs/` stay out of git.
- **Question 3 is settled, and the RPi 5 numbers are on a public page (2026-11-14).**
  - **Both emotion models stay, switchable as today** (question 3: 3b, not 3a). FER-Plus stays the
    installer's default, `IRO_EMOTION=deepface` picks deepface, and the agreed detector and pipeline
    settings were to go into both profiles (as planned then; they went into two new IRO profiles on
    2026-11-27, see above). The user's typed answer on 2026-11-13 was 3a, but the
    multiple-choice dialog they had declined said "Keep both switchable", and they confirmed that
    ([`requests/2026-11-14-dashboard-and-question-3.md`](requests/2026-11-14-dashboard-and-question-3.md)).
  - **The public dashboard:** https://prithiveenkumaarramkumar.github.io/EdgeCNNLatency/, served by
    GitHub Pages from the public repo `PrithiveenKumaarRamkumar/EdgeCNNLatency` (`main`, `index.html`).
    The user made it and a Word report from IRO's numbers. Claude published the page unchanged and
    linked it from the report. Commit there under the GitHub noreply address, since that repo is public.
  - **Copies of both, the report in its final version,** are in
    [`report-2026-11-14/`](report-2026-11-14/README.md). On the second laptop the user's files are in
    `Downloads\IRO`, where the final version replaced the report on 2026-11-14, once Word had closed it.
- **IRO is connected, and this branch exists (2026-11-13).**
  - **This branch, `iro-companion`,** is the user's branch for developing IRO as a companion, made from
    `iro-vision-bench` at their request. Its first commit adds IRO's own software untouched, with this
    handoff: [`../iro-robot/`](../iro-robot/README.md) holds `~/pi` (as `pi_prithiveen/`) and Jay's
    `~/pi2`.
  - **Reaching IRO:** the user connects through Raspberry Pi Connect. A machine on the same network can
    SSH to `irorobo@iro.local` once the user authorizes its key; `../iro-robot/README.md` says how.
  - **The user's rules there** (their words are in
    [`requests/2026-11-13-iro-connected.md`](requests/2026-11-13-iro-connected.md)):
    - develop only in `~/pi_prithiveen`, a copy of `~/pi` made on 2026-11-13;
    - leave `~/pi`, `~/pi2`, `~/robot-venv`, the firmware and the services alone;
    - no git on IRO: commit and push only from the laptop's checkout of this repo.
  - **Power:** IRO runs on a phone charger. It stopped answering near the end of a 100 MB transfer and
    came back from a fresh boot about five minutes later; the cause is unknown. Keep transfers small, and
    ask for the official 27 W supply before long runs.
  - **The vision benchmark on IRO is set up and smoke-tested** in `~/pi_prithiveen/vision-bench/`
    (2026-11-13). Its code went over as a `git archive` from the laptop, not a `git clone` on IRO.
    [`bench/vision-bench-2026-11-12/pi-setup-2026-11-13/`](bench/vision-bench-2026-11-12/pi-setup-2026-11-13/README.md)
    has the details:
    - the venv: Python 3.13.5, OpenCV 5.0.0.93, ONNX Runtime 1.31.1, MediaPipe 1.2.2;
    - two gaps in the runbook (`yolov8n.onnx` and `matplotlib`);
    - the command for the full run, with `setsid nohup`, since IRO has no tmux.
  - **The full run is done.** It ran on 2026-11-13, 16:33–17:44, at the user's go-ahead, after they
    turned the robot for better airflow.
    - Its results are in `docs/VISION_BENCH.md`, section 2, "On IRO's Pi 5", and in
      [`bench/vision-bench-2026-11-12/pi-2026-11-13/`](bench/vision-bench-2026-11-12/pi-2026-11-13/).
    - It ran throttled throughout. With no fan and a phone charger, the CPU averaged 1.79 of its
      2.4 GHz, and 82% of the run read 84 °C or more. No under-voltage was flagged.
    - **Fitting a fan and the official 27 W supply** would make IRO faster. The section 3 choices don't
      depend on it.
- **The vision benchmark is done, and the user agreed its recommendation, except its emotion model.**
  - **What the user asked for:** an indicative benchmark of memory, latency and accuracy for the
    vision models that could run on IRO's Pi 5, then an agreed choice of the models that fit its
    existing architecture. In their words, this branch is only about benchmarking vision models for
    facial emotion recognition.
  - **The next milestone's branch now exists:** `iro-companion`, this branch, for IRO as a companion
    that notices a person, looks toward them, responds appropriately and knows when to stay quiet. The
    user made it on 2026-11-13, before the consensus; adopting the agreed vision settings waited for the
    user's go-ahead (as planned then; done on 2026-11-27). Their roadmap is in `requests/`.
  - **The results and the proposal:** [`docs/VISION_BENCH.md`](../docs/VISION_BENCH.md). Its section 7
    asks the user four questions:
    1. YuNet at 0.7 by default, with RetinaFace at 0.7 as an equal candidate the Pi run settles, and
       MediaPipe dropped for IRO?
    2. `opencv_threads=1`, `min_face_px=34`, the person check on 1 thread, and either `camera.fps=15`
       or a detection-rate limiter?
    3. Keep FER-Plus and retire deepface?
    4. Do the fixes listed before the Pi run in this branch now?
    **Question 4 is answered:** yes (2026-11-12), and its fixes were made on 2026-11-13. **Questions
    1–3 are answered 1a, 2a and 3b, with IRO's numbers in hand** (section 7 has the options as they
    were put, and how the answers came):
    - YuNet 0.7, with RetinaFace 0.7 as the fallback and MediaPipe dropped;
    - `opencv_threads=1`, `min_face_px=34`, the person check in its own thread, and `camera.fps=15`;
    - both emotion models kept, switchable as today, rather than the recommended FER-Plus only
      (settled on 2026-11-14).
  - **What IRO's run says** (section 2, "On IRO's Pi 5"):
    - in real time at 30 fps on 1 OpenCV thread, YuNet 0.7 + FER-Plus takes about half a core and skips
      no frames;
    - RetinaFace 0.7 costs 1.8–1.9× as much and skips frames;
    - the person check has to leave the pipeline's thread;
    - FER-Plus and deepface cost the same on IRO.
  - **IRO's real camera settings** (lens, resolution) are still to be read on the robot; ask before
    opening the camera.
- **How it got here:**
  - **2026-11-11:** the user approved the design, including all of "Claude's calls". The plan
    (17 tasks) was written, then built with subagent-driven development.
    - Tasks 1–14 each had a fresh implementer and a fresh reviewer.
    - A whole-branch review followed (2 Critical, 5 Important), then one fix wave and a clean scoped
      re-review.
    - The full suite: 256 passed, 3 skipped on 2026-11-12 with the fine-tuned models present (254 passed, 5 skipped without them; two checks of their graphs skip).
  - **2026-11-12:**
    - C5 and C6 were trained, about 2 h 50 min in all.
    - The full benchmark ran in 88 minutes, on AC.
    - Plausibility checks: FER-Plus training leakage, the laptop's sustained clock, why C5's int8 copy
      collapsed, and YuNet's threshold.
    - An adversarial reviewer argued against the recommendation, and its numbers were rerun before
      they went into the doc.
  - **The user's rules, all held:**
    - long runs only after their go-ahead;
    - no camera or mic opened;
    - nothing committed until they asked, on 2026-11-12.
  - **Decisions Claude took on the user's behalf:** [`vision-bench-rulings.md`](vision-bench-rulings.md),
    each with its cost if wrong.
- **Codex:**
  - `/codex:adversarial-review` approved the design on 2026-11-11.
  - On 2026-11-12 it was blocked on the code: the diff was too large to embed, and the policy stopped
    Codex reading the repo. So no Codex verdict exists for the code yet; see `codex-review.md`.
  - `/codex:review` was blocked both times.
  - On 2026-11-13 both commands were blocked again, on the fixes before the Pi run.
- **In git since 2026-11-14, through Git LFS:** the models: the downloads, the Mini-Xception port, the two
  fine-tuned classifiers and their int8 copies, and the YOLOv8n exports.
- **Not in git, rebuilt by the setup below:**
  - `data/vision_bench/`;
  - the run folders.
  - The results themselves are in `bench/vision-bench-2026-11-12/`.
- **Code changed on the second laptop on 2026-11-10:** commit 405c2c9 on `iro-autonomy-handoff`, also
  in this branch. Six new tests, 89 in all.
  - **A racy bridge test:** it now waits for the count it checks.
  - **Relative paths in iro's config:** `backend.pi_dir`, `decider.edgewatch_dir`, `decider.log` and
    `bridge.secret_file` are now read from where iro starts, before the pi backend moves into `~/pi`.
  - **`decider.model_dir` and `decider.python`:** relative values are now relative to
    `decider.edgewatch_dir`, and a bare interpreter name (`python3`) is looked up on PATH.
- **Checked on the second laptop:** the full setup, both test suites, `laya check`, `iro doctor` and
  `laya-bench`. The numbers are under "Measured on the second laptop".

## Known issues (1 and 5 settled on 2026-11-27)

Claude's `/code-review` found these on 2026-11-10, next to the code it reviewed. They are outside the
benchmark's scope. Fix the open ones (2-4) when the user asks.

1. **Fixed on 2026-11-27,** in `3e92563`: `iro-body.service` now passes `decider.edgewatch_dir`.
   **The body service's decider ignored the installer's edgewatch checkout:**
   - `iro-autonomy/scripts/install_pi.sh` finds the edgewatch checkout that `iro-autonomy/` sits in,
     and uses it for the eyes and the Laya install.
   - But `systemd/iro-body.service` passes only `--config iro.toml`, so the decider looks in
     `~/edgewatch`. It then logs "Laya unavailable", or silently uses a stale copy if one exists.
   - **Fix:** render `--set 'decider.edgewatch_dir="@EDGEWATCH@"'` into the unit.
2. **`python -m iro laya-bench --every 0` breaks the replay.** edgewatch skips writing
   `states.jsonl`, so the replay fails. With a reused `--out`, it silently replays the previous run's
   states instead. **Fix:** reject `--every` ≤ 0, and clear old states files before the run.
3. **`LayaProcess.close()` leaks a pipe.** It closes only the worker's stdin, so every LayaProcess
   leaks its stdout pipe (a `ResourceWarning` under `pytest -W default`).
4. **`laya-bench` needs edgewatch installed in `decider.python`.** It runs `python -m edgewatch`
   without `PYTHONPATH`. The default `.venv` has edgewatch installed, so this bites only with a custom
   interpreter.
5. **Resolved on 2026-11-27:** the installer now pins pip's opencv-python-headless 5.0.0.93, as measured on IRO,
   and no longer installs apt's OpenCV.
   **The installer's OpenCV may have been too old for YuNet.** The installer built edgewatch's venv on
   apt's `python3-opencv`, and YuNet's 2023mar model may need 4.8 or later. IRO runs trixie, where apt's
   OpenCV is 4.10, which the benchmark didn't use. The benchmark measured pip's 5.0.0.93, so the installer
   now pins that.

## What this branch is

The user is building **IRO**, a replica of One Kind Artifact's Oka Mushroom Mori companion robot.
- **Hardware:** a Raspberry Pi 5 and two ESP32 boards. BODY drives the Roomba wheels, the head lift
  and the head turn; EYES drives two round screens.
- **Senses:** an Arducam OV9782 USB camera, two INMP441 I2S microphones, and a MAX98357A speaker.
- **Existing software:** the robot's `~/pi` folder (Vaidehi's version), documented in
  [`assets/IRO_Architecture_pi.pdf`](assets/IRO_Architecture_pi.pdf). That code is only on the
  robot, not in any repo here.
- **Today it is teleoperated:** an operator presses keys in `teleop.py`, which plays one of 25
  scenes (page 8 of the PDF: eyes, sound and head/lift moves).

The goal is **autonomy with a manual teleop override**. Scope agreed with the user: IRO stays
**sounds-only**, with no speech and no conversation; its cute sounds are packaged in `~/pi`.

`iro-vision-bench` is `iro-autonomy-handoff` plus the vision-benchmark design and the second laptop's
handoff. `iro-autonomy-handoff` is `local-cpu-emotion-fer` plus the IRO work. Together they add:

| Path | What |
|---|---|
| `iro-autonomy/` | The robot-side repo, previously separate (never committed on its own). The body service, reflexes, arbiter, the Laya decider, voice direction, ZeroClaw bridge and MCP tools, teleop client, Pi installer, systemd units. 89 tests. |
| `src/edgewatch/emotion/bench.py`, `cli.py` | `emotion bench --states [SECONDS]`: saves each config's `/state` every 0.2 s of clip time, which `python -m iro laya-bench` replays. Test in `tests/test_emotion_fer.py`; documented in `docs/EMOTION_FER.md`. |
| `docs/superpowers/specs/` | The vision-benchmark design (approved on 2026-11-11), the 2026-11-27 design and plan for iro-companion's first work, and the two research notes behind the benchmark. |
| `handoff/` | This file, the assets that were only on the first laptop, the benchmark reports from all three laptops, the user's requests (`requests/`), small tools and the research scripts (`tools/`), the Codex review record, and copies of the Claude memory notes. |
| `handoff/iro-architecture.excalidraw` | The drawing: which model runs where, and every measured performance and latency number with its conditions (first laptop, 2026-11-09). Open it at excalidraw.com (File > Open) or with the VS Code Excalidraw extension. Regenerate it with `python handoff/tools/make_architecture_drawing.py handoff/iro-architecture.excalidraw`. |
| `handoff/iro-architecture.png` | The user's edited version of that drawing (photo of the robot, logos, doodles), exported as PNG. Its edits are not in the `.excalidraw` file. |
| `prompt.txt` | The kickstart prompt for the next Claude Code session. |

## The architecture that was built (the user chose it)

```
camera ─► edgewatch emotion profile (owns the camera, :8765)
            FER-Plus (configs/iro_fer.yaml, default) or deepface (configs/iro_deepface.yaml)
                 │ GET /state 10x/s
                 ▼
          iro body service (127.0.0.1:8770; the only owner of the boards)
            reflexes (<0.2 s): track the face, turn toward a voice, ack speech
            decider (Laya, ~1-2 s on the laptop): which scene, from a short menu
            arbiter: stop > teleop > agent > decider > reflex
            bridge ─► ZeroClaw agent on a local Ollama model (optional, 20-45 s per turn, estimated)
                 ▼
          ~/pi Director (25 scenes), Eyes, Head, Wheels ─► BODY / EYES ESP32
operator ─► python -m iro teleop: always wins
```

### How the design got here (decisions, with the reasons)

1. **`saras_ai_robot_v2`** (a Claude Code + MCP robot-car starter) was judged incompatible with
   IRO's serial protocol as it stands.
2. The user chose **ZeroClaw** (zeroclaw-labs, commit a0c90482e) with a local model, in place of
   Claude Code + MCP, and **edgewatch's emotion profile** as the eyes.
3. **Split agreed:** edgewatch owns the camera, one body service owns the boards, and the agent
   acts through MCP tools. Teleop always wins.
4. **Latency:** the LLM path is too slow to react with: estimated 20-45 s per turn on the Pi's CPU,
   never measured. So reflexes handle the instant part, and the user leaned toward **Laya** for
   fast decisions, with ZeroClaw off the reaction path.
5. **Honcho** (memory and learning service) and **Reachy Mini** (Pollen Robotics) were reviewed.
   From Reachy Mini came the voice-direction idea, implemented as `doa.py`. Honcho was not
   adopted: it needs Postgres and an LLM, which is too heavy and slow for the reaction path.
6. **Laya over all 25 scenes, tested zero-shot** (`tools/laya_scene_probe*.py`, 8 hand-written
   situations): 6 of 8 acceptable answers. It matched the emotion word to the scene of the same
   name (a sad face got `sad`, an angry face got `annoyed`) and ignored an instruction not to
   mirror. With 11+ options its fitted temperature (0.10) makes every answer read 100% confident.
   With 5-option menus it got 7 of 8, and its confidence varied. Laya's input budget is 192
   tokens for the question and options, so 25 described scenes get truncated.
7. **The decider therefore picks from short per-situation menus** (3-5 scenes plus "nothing";
   all expressive scenes reachable). `sleep`, `wake`, `ack`, `tired_mind` and `answer` are never
   offered. There is a `never` rule (no annoyed, huff or laughing at a sad, angry or scared face)
   and a stale check (drop the answer if the face left or changed, or after 6 s).
8. **Both emotion models stay, with a switch.** The user observed that deepface gives the better
   spread of emotion scores, while FER-Plus is lighter and more edge-efficient. The robot uses
   `IRO_EMOTION_CONFIG` (installer: `IRO_EMOTION=fer|deepface`, default fer). The benchmark is
   `python -m iro laya-bench --emotion deepface|fer|both`. On 2026-11-14 the user confirmed this again,
   over the vision benchmark's advice to retire deepface (question 3 in `docs/VISION_BENCH.md`, section 7).
9. **On a real clip, Laya's "confidence" (1 - normalized entropy) gated almost everything.** So the
   gate became the top probability (at least 45%). When Laya is unsure or fails, IRO plays the
   reflex table's scene (sad → comfort, an arrival → hello), so it never does worse than the table.
10. **Teleop scenes are logged** with what IRO saw (`~/.local/share/iro/decisions.jsonl`). That
    is the training data for fine-tuning Laya to choose from the full set the way the operator
    does. Fine-tuning needs PyTorch, which the first laptop couldn't load (the second one could).
11. **(2026-11-10) Vision models get measured before the milestone.** The user's pasted comparison
    of FER models quoted accuracies above anything published. So the design measures every
    candidate the same way: detector + classifier, memory, latency and accuracy, laptop first and
    the Pi later with the same command. See the design doc.

## Measured on the first laptop (conditions matter)

Surface Laptop 3 (i7-1065G7, 4 cores), **on battery, at about 49% charge**, Windows 11, Python
3.14. Reports: [`bench/`](bench/).

**The emotion models on the 29-second face test video** (`assets/faces_test.mp4`, made from
edgewatch's 20 test photos, 1280×720, 15 fps), every frame processed:

| | deepface (YuNet) | FER-Plus (MediaPipe) |
|---|---|---|
| Detector, ms per frame (p50) | 42.7 | 10.3 |
| Emotion model, ms per frame | 9.8 | 5.8 |
| Frames per second | 11.5 | 21.0 |
| Top probability / spread (entropy 0..1) of the closest face | 0.71 / 0.36 | 0.86 / 0.20 |
| Seconds by emotion | happy 12, angry 7, sad 5, neutral 4 | neutral 16, happy 11 |

**Laya (int8, 2 threads) choosing scenes on those states.** This is the table from
[`bench/laya-bench-first-run/report.md`](bench/laya-bench-first-run/report.md), with the later gate
(top probability at least 45%, table fallback):

- **Arrivals:** happy at 69%/56% (deepface input) and 61%/55% (FER input), so Laya decided.
- **Sad face:** comfort 37%, so unsure, and the table's comfort plays.
- **Angry face:** nothing 34% against comfort 32%, so unsure, and the table's comfort plays.
- **Calm watcher (FER only):** listen 26%, so unsure, and nothing plays.
- **Speed:**
  - 1.1-1.7 s per decision when the CPU was free;
  - up to 6 s when it was busy;
  - `iro doctor` measured 1.1-1.2 s.
- **Stale drops:** the clip changes expression every ~5 s, so some answers came after the face had
  changed and were dropped. How many depends on Laya's delay:
  - CPU busy, Laya ~6 s: 3 of 4 deepface answers dropped;
  - Laya 1.2-1.4 s times 2.5 (about 3 s, a guess at the Pi): 2 of 4 dropped.

  (Corrected 2026-11-09: an earlier version said almost all were dropped at 2.5 times. That came
  from a replay bug, since fixed, which applied the clip's last answers 60 s late.) The drawing
  `iro-architecture.excalidraw` charts these delays.
- **Scale:** no labels, one clip, photos rather than IRO's camera. These numbers show how the two
  models differ, not which is more accurate.

## Measured on the second laptop (2026-11-10 and 11)

The same model as the first laptop: Surface Laptop 3, Windows 11, Python 3.14.10. Reports and
conditions: [`bench/second-laptop-2026-11-10/`](bench/second-laptop-2026-11-10/README.md).

- **Setup checks, 2026-11-10.** On battery at 92% falling to 40%, Balanced power plan, with Chrome
  keeping 40-70% of the CPU busy.
  - `laya check --model laya-en-fp32 --limit 3`: **PASS** (12 of 12 rows equal to the official
    laya 0.3.4).
  - `iro doctor`: Laya int8 with 2 threads took 1.17-1.40 s per decision.
  - `emotion bench` on the face test video: deepface 11.5 fps, FER-Plus 22.4 fps (first laptop: 11.5
    and 21.0).
  - `laya-bench`: Laya p50 1244 ms (deepface states) and 1305 ms (FER states).
  - Laya gave the same answers as on the first laptop, with the same probabilities.
- **Tests, 2026-11-11 at 00:55.** On AC power at 86%, CPU 13% busy:
  - edgewatch: **88 passed, 3 skipped** in 125 s. The skipped ones need the optional face-structure
    models (mtcnn, haar, mediapipe), which are not installed.
  - iro-autonomy: **89 passed** in 15.5 s.
- **What that laptop could and couldn't run:**
  - **Blocked:** the same application control as the first laptop blocked unsigned `.exe` files:
    llama.cpp's server, the venv launchers, and Git Bash's `sort` and `timeout`.
  - **Worked:** VC++ 14.50 is installed, so **PyTorch 2.15 CPU imports and trains** there. The first
    laptop's old runtime blocked it.
  - **Codex:** `/codex:review` was blocked, while `/codex:adversarial-review` ran when its diff was
    small (the design doc). It was blocked on the 18,500-line code diff (2026-11-12).
- **The vision benchmark, 2026-11-12.** On AC, Balanced, with 12–33% CPU from other programs before
  each phase. The results, every number with its conditions, the YuNet threshold runs and the check
  scripts are in [`bench/vision-bench-2026-11-12/`](bench/vision-bench-2026-11-12/); the summary is
  [`docs/VISION_BENCH.md`](../docs/VISION_BENCH.md).
  - **Training (`.venv-torch`, 4 threads, 112 px):**
    - MobileNetV3-Small: 9 epochs in 76 min, PublicTest 66.2%;
    - EfficientNet-Lite0: 3 epochs in 91 min, PublicTest 61.7% (28.7 min per epoch);
    - before quantizing, each scored within 0.23 and 0.64 points of its training accuracy.
  - **The full run:** 88 minutes. Accuracy took 9 min, speed 15, detectors 36, person under 1 and
    e2e 27.
  - **This laptop's sustained clock.** Multi-core work runs at full turbo for about 20 s, then
    drops to the 15 W limit: YOLOv8n 640 on 4 threads goes from 64–71 ms to about 132 ms per call,
    while 1 thread barely changes. The benchmark times everything back to back, so its rows are the
    sustained state. Its Pi factor (1.41) holds at 4 threads; 1-thread Pi estimates are about 2×
    optimistic.
  - **Memory.** EfficientNet-Lite0 training needs about 3.6 GB. With Chrome holding 5.3 GB of the
    16.7 GB, Claude Code's low-memory guard killed the idle session's background job a minute in. It
    finished after the user closed Chrome.

## Measured on the third laptop (2026-11-27)

The same model again: Surface Laptop 3, Windows 11 Enterprise, Python 3.14.10, with the venvs pinned to the second
laptop's versions. Details are in `memory/third-laptop.md`.

- **Conditions, "before the work" rows** (2026-11-27, 20:45-20:50 UTC): on AC, Balanced plan, 15-28% CPU busy from
  other programs, about 6 GB RAM free.
- **Conditions, "after the work" rows:** they ran hours later, and their conditions were not recorded.

| Check | Third laptop | Second laptop |
|---|---|---|
| edgewatch tests, iro-companion before the work | 280 passed, 3 skipped, 161 s | 280 / 3, 284 s on battery |
| edgewatch tests, after the work (`45c5571`) | 316 passed, 3 skipped, 253 s on `45c5571` (277 s on the same code just before it was committed as `3e92563`; 181 s in the fix wave's run) | – |
| iro-autonomy tests | 89, then 126 after the work | 89 |
| `laya check --model laya-en-fp32 --limit 3` | PASS, 12/12 | PASS, 12/12 |
| `iro doctor`, Laya int8 on 2 threads | 758-1039 ms per decision | 1.17-1.40 s |
| `laya-bench` with the laptop profiles, Laya p50 | 787 / 798 ms | 1244 / 1305 ms |
| `emotion bench`, deepface / FER-Plus | 23.7 / 40.6 fps | 11.5 / 22.4 fps |

- **Laya's answers** were the same as on the first laptop.
- **The IRO profiles' runs:**
  - the real-time runs are above, under "Where things stand (2026-11-27)";
  - `laya-bench` with the IRO profiles gave Laya p50 1018 / 1119 ms, against 787 / 798 ms earlier that day. The cause
    was not found: `laya-bench` recorded no conditions of its own. It ran after the four real-time runs (190 s in all),
    and a throttled CPU is possible but unmeasured;
  - all are in `bench/iro-companion-2026-11-27/`.

## Not verified anywhere yet

- **Anything on IRO itself.** `iro-autonomy/src/iro/backend/pi.py` was written from the PDF, not
  from the `~/pi` code. On the robot, run `python -m iro doctor` first: it prints the real
  signatures, and any fixes go in that one file.
- **ZeroClaw at runtime.** The first laptop blocked unsigned `.exe` files, so only its config schema
  and docs were used. Run `zeroclaw --config-dir ~/.config/iro/zeroclaw doctor` on the Pi.
- **Speed on the Pi 5:**
  - Laya's speed, the full service as installed (the acceptance run, design section 5) and the Ollama model's turn
    time;
  - the vision candidates were measured on IRO on 2026-11-13, throttled (`docs/VISION_BENCH.md`, section 2).
- **The person check and the camera cap on IRO's real camera.** The cap is covered only by unit tests, because files
  bypass it. The person check is measured only on the laptop.
- **Voice direction on the real mics:** mic spacing, `head_deg_per_s`, echo, motor noise, and
  sharing the mics with the `~/pi` Listener.
- **Tuning:** the tracking gains, the decider's menus and its 45% threshold are first guesses.
- **The user's own webcam:** never switched on. Ask before doing it.

## Setting up the new machine

```bash
git lfs install                           # once per machine, so the clone brings models/ (3.26 GB, Git LFS)
git clone https://github.com/PrithiveenKumaarRamkumar/edgewatch.git && cd edgewatch
git checkout iro-companion                # the branch to run from
git lfs pull                              # only if models/ holds small text pointer files instead of the models
python -m venv .venv                      # Python 3.11+; all three laptops used 3.14
.venv/bin/python -m pip install -e ".[cv,dev,local]"      # Windows: .venv\Scripts\python
# FER-Plus: MediaPipe without its opencv-contrib dependency (docs/EMOTION_FER.md)
.venv/bin/python -m pip install --no-deps mediapipe==1.2.2 && .venv/bin/python -m pip install absl-py flatbuffers matplotlib sounddevice
# the models come with the clone (Git LFS). The next four lines rebuild them only if models/ is missing:
.venv/bin/python -m edgewatch --config configs/emotion.yaml emotion install          # YuNet, deepface's model, Haar
.venv/bin/python -m edgewatch --config configs/emotion_fer.yaml emotion install      # BlazeFace and the others
mkdir -p models/emotion && cp handoff/assets/ferplus_pd.onnx models/emotion/          # the converted FER-Plus model
.venv/bin/python -m edgewatch --config configs/local.yaml laya install                # Laya: 0.85 GB download, ~3.5 GB free needed
.venv/bin/python -m pytest                                                            # edgewatch tests (no -q: pyproject has it)
.venv/bin/python -m edgewatch --config configs/local.yaml laya check --model laya-en-fp32 --limit 3   # must print PASS

cd iro-autonomy
python -m venv .venv && .venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest                                                            # 126 tests (2026-11-27)
.venv/bin/python -m iro --backend sim --set 'decider.edgewatch_dir=".."' doctor       # times one Laya decision
.venv/bin/python -m iro --set 'decider.edgewatch_dir=".."' laya-bench --video ../handoff/assets/faces_test.mp4
cd ..

# the vision benchmark trains and ports models with PyTorch, in a venv of its own (.venv-* is git-ignored)
python -m venv .venv-torch && .venv-torch/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-torch/bin/python -m pip install -r scripts/requirements-torch.txt                # timm, h5py, onnx, onnxruntime, ultralytics

# the vision benchmark (docs/VISION_BENCH.md), only to rerun it; close big apps (Chrome) first. Its models are in
# models/ already (Git LFS), so a rerun needs only the prepare line; the rest rebuilds the models from scratch.
.venv/bin/python -m edgewatch emotion install --catalog                    # every catalog download
.venv-torch/bin/python scripts/port_mini_xception.py                       # Mini-Xception (C3) from its Keras weights
.venv-torch/bin/python scripts/export_yolov8n.py                           # YOLOv8n 640 and 320, into models/yolo/
.venv/bin/python -m edgewatch bench vision --bench configs/bench_vision.yaml --bench-set "vision.phases=[prepare]"   # FER2013, FER+, WIDER val, clips: ~0.5 GB
.venv-torch/bin/python scripts/train_fer_cnn.py --arch mobilenetv3_small --max-minutes 90    # C5: 76 min on the second laptop
.venv-torch/bin/python scripts/train_fer_cnn.py --arch efficientnet_lite0 --max-minutes 96   # C6: 91 min; needs ~3.6 GB RAM
.venv/bin/python -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz --models-dir models/emotion   # int8 copies, after a float check
.venv/bin/python -m edgewatch bench vision --bench configs/bench_vision.yaml   # the whole run: ~90 min on AC; wait for the user's go-ahead
```

- **Versions that worked on the second laptop** (Windows, Python 3.14.10):
  - **edgewatch's `.venv`:** onnxruntime 1.31.1, opencv-python-headless 5.0.0.93, mediapipe 1.2.2
    (`--no-deps`) with protobuf 7.36.2, numpy 2.5.4, onnx 1.23.2, tokenizers 0.23.3,
    huggingface_hub 2.4.0;
  - **iro-autonomy's `.venv`:** numpy 2.5.4, pytest 9.2.0;
  - **`.venv-torch`:** torch 2.15.0+cpu, torchvision 0.29.2+cpu, timm 1.0.31, h5py 3.16.0, numpy
    2.5.4, onnx 1.23.2, onnxruntime 1.31.1, and ultralytics 8.4.211 (which installed onnxslim 0.1.99
    itself).
- **The fall pipeline** (`HANDOFF.md`) also needs `VisionLearning_Project.mp4` in `~/Downloads/`. It
  is in `handoff/assets/`. Then run `edgewatch demo-set`, and the YOLO and VLM downloads listed
  there.
- **Paths:**
  - Since `f99e2f8` (2026-11-29), `decider.edgewatch_dir` defaults to `~/pi_prithiveen/edgewatch` and `backend.pi_dir`
    to `~/pi_prithiveen`, IRO's layout. On a laptop, pass `--set 'decider.edgewatch_dir=".."'` from `iro-autonomy/`.
  - Relative paths in iro's config are read from where iro starts (since 405c2c9). So `".."` from
    `iro-autonomy/` works for `doctor`, `laya-bench` and the body service.
  - On the Pi, the installer finds the edgewatch checkout that `iro-autonomy/` sits in. That covers the eyes, Laya's
    file check and the body's decider (`iro-body.service` passes `decider.edgewatch_dir` and `backend.pi_dir`).
    Laya's files are copied from the laptop (`iro_send.py --models`), not converted on the Pi. Hand-run `iro doctor`
    and `laya-bench` on IRO need no `--set`: the defaults already name `~/pi_prithiveen`.
- **Windows-only restrictions:** `winrt.py`'s `msvcp140.dll` preload, and the advice to run
  everything as `python -m`, came from the laptops' restrictions, which all three laptops had. Check
  whether the new machine has them; on Linux or macOS they don't apply.
- **Learned on the third laptop (2026-11-27):**
  - **Check the Windows profile first.** `Get-CimInstance Win32_UserProfile` shows status 1 for a temporary profile,
    and sign-out deletes a temporary profile.
  - **Install pinned versions** to match the measurements: onnxruntime 1.31.1, opencv-python-headless 5.0.0.93,
    numpy 2.5.4, onnx 1.23.2, tokenizers 0.23.3, huggingface_hub 2.4.0, protobuf 7.36.2 and pytest 9.2.0. Use a pip
    constraints file.
  - **Don't pass `-q` to pytest.** `addopts` already has it, and a second one hides the summary line.
  - **Run the two suites one after the other.** Claude Code killed a run of both at once for low memory.
  - **Codex only reads the repo once its Windows sandbox is on.** Check `codex doctor` first. If the sandbox says
    disabled, propose adding `[windows] sandbox = "unelevated"` to `~/.codex/config.toml`, and change it only with the
    user's OK (it was answer 7a on the third laptop).
  - **The LFS pull of `models/`** took 4.5 minutes.

### Reaching IRO from a new machine

Do this only when the user says IRO is connected. Follow `iro-bringup-runbook.md`:
1. **Make this machine's own SSH key** (`ssh-keygen -t ed25519 -f ~/.ssh/iro_ed25519`). The third laptop's key
   stays on that laptop.
2. **Give the user the step-0 line,** rebuilt with the new `.pub` line and the start of its fingerprint, to paste
   through Raspberry Pi Connect.
3. **Check IRO's host key** against `SHA256:ieA0kFTCUndVWpd7vtVVvtBsGz1b/xvBs/nSaVTQwNc` before trusting it (step 1).
4. **Bring IRO's checkout up to date.** It was left at `02c54fe`, a few docs-only commits behind GitHub:
   ```bash
   git remote add iro iro:pi_prithiveen/edgewatch
   GIT_LFS_SKIP_PUSH=1 git push iro iro-companion
   ```
5. **Run the read-only survey** (step 2) before anything else.

If `iro.local` doesn't resolve (the hotspot drops mDNS now and then), use the address the user reads from
`hostname -I` on IRO. It was 10.129.155.80 on 2026-11-13 and 2026-11-30.

## What was on the laptops, and where it is now

**The first laptop (until 2026-11-09):**

| On the first laptop | Now |
|---|---|
| `~/iro-autonomy` (separate folder, `git init`, never committed) | `iro-autonomy/` in this branch |
| edgewatch's uncommitted `--states` change | committed in this branch |
| `~/Downloads/IRO_Architecture_pi 1.pdf` | `handoff/assets/IRO_Architecture_pi.pdf` |
| `~/Downloads/VisionLearning_Project.mp4` (the team's eldercare demo) | `handoff/assets/VisionLearning_Project.mp4` |
| `models/emotion/ferplus_pd.onnx` (converted once with TensorFlow 2.19 in a separate Python 3.12 venv) | `handoff/assets/ferplus_pd.onnx`; to rebuild it: `scripts/convert_fer_model.py` from [vicksam/fer-model](https://github.com/vicksam/fer-model) |
| the 29-second face test video (scratchpad) | `handoff/assets/faces_test.mp4` |
| the rest of `models/` (4.8 GB: Laya, VLMs, YOLO, emotion models) | the second laptop's 3.26 GB of models (Laya, the LFM2.5-VL VLM, YOLO, the emotion models) are in git through Git LFS since 2026-11-14; the setup commands above download anything else |
| `data/demo` (clips and frames) | rebuild: `python -m edgewatch demo-set` from the demo video |
| `~/custom-emotion-model/fer-model` (the user's checkout) | public: github.com/vicksam/fer-model |
| `~/zeroclaw/zeroclaw` (clone at a0c90482e) | public: github.com/zeroclaw-labs/zeroclaw |
| `~/honcho/honcho`, `~/pollen_robotics/reachy_mini`, `~/saras/saras_ai_robot_v2`, `~/facial_reaction/...` | reviewed only; nothing from them is needed |
| scratchpad probe scripts, the stand-in ZeroClaw webhook, the benchmark reports | `handoff/tools/`, `handoff/bench/` |
| Claude Code memory notes | `handoff/memory/` (read them; recreate any that still apply in the new session's memory) |

**The second laptop (2026-11-10 and 11):**

| On the second laptop | Now |
|---|---|
| Claude Code memory notes | `handoff/memory/`, updated: `MEMORY.md` is the index, and `second-laptop.md` describes that machine |
| the user's requests and answers (chat only) | `handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md`, word for word |
| the research agents' reports (chat only) | `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-fer.md` and `-research-pi5.md` |
| the research scripts (scratchpad) | `handoff/tools/research/` (all but `ob_perf.py`; see its README) |
| the `laya-bench` runs and the `laya check` output | `handoff/bench/second-laptop-2026-11-10/` |
| `.venv-torch` (torch 2.15.0+cpu, then torchvision, timm, ultralytics and the rest) | not in git; the setup above rebuilds it |
| `models/emotion/` for the benchmark (downloads, `mini_xception.onnx`, the fine-tuned `mobilenetv3_small_fer2013.onnx` and `efficientnet_lite0_fer2013.onnx` with their `.json` sidecars, and three int8 copies) and `models/yolo/yolov8n_{640,320}.onnx` | in git through Git LFS since 2026-11-14 (the user asked); the setup above can still rebuild them, about 3 h of it training C5 and C6 |
| `data/vision_bench/` (FER2013 + FER+ as one `.npz`, WIDER FACE val, the two clips, the speed inputs; ~0.5 GB) | not in git; the `prepare` phase rebuilds it |
| the benchmark runs (`runs/20261112-153427-vision-bench/`, the YuNet threshold runs, the training logs) | the results: `handoff/bench/vision-bench-2026-11-12/` (report, `vision_results.json`, PrivateTest probabilities); the e2e event logs were not kept |
| the scratchpad check scripts (leakage, sustained clock, C5 int8, pipeline memory, the adversarial review's) | `handoff/bench/vision-bench-2026-11-12/checks/` |
| the subagent-driven ledger, briefs, reports and review packages (`.superpowers/sdd/`, git-ignored) | not kept; every ruling is copied into `handoff/vision-bench-rulings.md` |
| partial downloads made during the research (FER+ labels, Mini-Xception weights, papers, the first bytes of wheels and models) | not kept; the research notes give each URL and size |
| `~/Downloads/IRO_Architecture_pi 1.pdf` | byte-identical to `handoff/assets/IRO_Architecture_pi.pdf` |
| `~/Downloads/IRO/` (2026-11-14: the user's RPi 5 report and dashboard) | `handoff/report-2026-11-14/`, with the report in its final version; the dashboard is also public (EdgeCNNLatency) |
| `models/` (3.26 GB) | in git through Git LFS since 2026-11-14 |

**IRO (2026-11-13):**

| On IRO | Now |
|---|---|
| `~/pi` (Vaidehi's version) and its copy `~/pi_prithiveen` | `iro-robot/pi_prithiveen/`, untouched in this branch's first commit; development continues there and in `~/pi_prithiveen` |
| `~/pi2` (Jay's version) | `iro-robot/pi2/`, untouched |
| the Vosk speech model (107 MB, identical in all three folders) | stays on IRO; its checksums are in `iro-robot/` |
| the second laptop's SSH key for IRO | `~/.ssh/iro_ed25519` on that laptop only; a new machine makes its own (`iro-robot/README.md`) |

**The third laptop (2026-11-27):**

| On the third laptop | Now |
|---|---|
| Claude Code memory notes | `handoff/memory/`, with `third-laptop.md` added |
| the user's messages (chat only) | `handoff/requests/2026-11-27-third-machine.md`, word for word |
| the Cactus and Ultralytics scans (chat only) | `handoff/research/2026-11-27-cactus-mirage-and-ultralytics.md` |
| the subagent-driven ledger, briefs, reports and review packages (`.superpowers/sdd/`, git-ignored) | deleted after this handoff; every ruling and open minor is in `handoff/iro-companion-rulings.md` |
| the Codex config change (`~/.codex/config.toml`) | documented in `memory/third-laptop.md` and `codex-review.md` |
| `data/iro_companion/` (the 640×480 clips, 15-fps eldercare) | not in git; `bench/iro-companion-2026-11-27/realtime_iro.py` rebuilds them |

**Tools:**
- `tools/laya_scene_probe.py`: the 25-scene vs 5-scene probe. Run it with edgewatch's Python:
  `python handoff/tools/laya_scene_probe.py <edgewatch dir> models/laya/en int8`. The `_steer`
  variant adds the "don't mirror" instruction.
- `tools/fake_zeroclaw.py`: a stand-in for ZeroClaw's webhook channel on 127.0.0.1:8771. It checks
  the HMAC signature, prints each observation, and replies to the body service's `/agent/reply` on
  :8770. Usage: `python handoff/tools/fake_zeroclaw.py <secret>`, with the same secret in
  `IRO_WEBHOOK_SECRET` for `python -m iro body`.
- `tools/research/`: the checks behind the research notes (wheels for the Pi, its 16 KB pages, FER+
  row alignment, ONNX inputs). See its README.

## Next steps, most useful first

**As of 2026-11-27:**

**First, before IRO is touched again:** verify, rule on and fix Codex's 6 findings of 2026-11-30
(`codex-review.md`), with tests and a review. Then the list below.

**Status on 2026-11-30:**
- A was done on this laptop on 2026-11-27.
- B is installed on IRO.
- C has been read: MJPG only at 640x480.
- D passed as short runs: `bench/iro-bringup-2026-11-30/`.
- Next on IRO:
  - the 30-minute run, once the cooler is fitted;
  - calibrating the tracking signs (`tracking.head_sign`, `look_sign`) with the user watching;
  - then E: the person check in behaviour.

A. **On a new machine:** the setup above, then both test suites, `laya check` and `iro doctor`. Record the speed next
   to the laptops'. As of 2026-11-30 the suites give 328 passed and 3 skipped, and 365 passed and 2 skipped.
B. **Make `install_pi.sh` follow the user's IRO rules before anything is installed on IRO.** Done on the laptop on
   2026-11-29 (see "Where things stand (2026-11-29)"); it runs on IRO by the runbook. Kept below as it stood on
   2026-11-27:
   - On 2026-11-27 it installed `iro` into `~/robot-venv`, drove `~/pi` (`PI_DIR`), used the edgewatch checkout it sat in
     (falling back to `~/edgewatch`; `iro.toml`'s `decider.edgewatch_dir` then defaulted to `~/edgewatch` for
     hand-run commands), and added systemd user units.
   - When it had to create edgewatch's venv, it ran `sudo apt install -y python3-venv` (`install_pi.sh:57`), its only
     `sudo` command and a system-wide change.
   - It also writes outside the checkout:
     - `~/.config/iro/`: the webhook secret, `iro.env` and ZeroClaw's config;
     - `~/.local/share/iro/workspace`;
     - the units in `~/.config/systemd/user/`, then `systemctl --user daemon-reload`;
     - the Ollama model, through `ollama pull`.
   - The rules say: develop only in `~/pi_prithiveen`, and leave `~/pi`, `~/robot-venv` and the services alone.
   - Ask the user how each should map. For example:
     - a venv of `~/pi_prithiveen`'s own;
     - `PI_DIR=~/pi_prithiveen`;
     - edgewatch under `~/pi_prithiveen`, brought over with `git archive` (check whether `git archive` carries the Git
       LFS model files, or copy `models/` separately);
     - whether new user units are acceptable.
C. **Read IRO's real camera settings.** Ask first. For example, `v4l2-ctl --list-formats-ext`: does the Arducam offer
   15 fps at 640×480, or will the cap do the work?
D. **The IRO acceptance run** (design, section 5). It needs the user's OK, this machine's SSH key authorized on IRO,
   and ideally the 27 W supply and a fan.
   - Run 30 minutes as installed, with iro-body and Laya running, logging the clock, the temperature and the throttle
     flags.
   - The proposed pass criteria:
     - delivered fps 15 ± 10%;
     - frame age p95 under 0.2 s;
     - person-result age at most 1.0 s;
     - no frames skipped because of the person check;
     - peak memory and CPU share recorded.
E. **Use the person check in behaviour:** for example, someone present but turned away; a quiet room for
   `stay quiet`. Measure it with `laya-bench` (it was 6a, `/state` only, this time).
F. **Benchmark YOLO26n-pose as the person check,** and Mirage as an optional scene-facts worker. See
   `research/2026-11-27-cactus-mirage-and-ultralytics.md`, which also gives the pass criteria.
G. **The minors still open** in `iro-companion-rulings.md`, when the user asks.
H. **Optional:** that Codex review of the benchmark's code (earlier list, item 2). Ask first.

**The earlier list (2026-11-14), still valid where it isn't done:**

1. **On the new machine:** run the setup above. Install Git LFS first, so the models come with the clone.
   - Both test suites must pass, `laya check` must print PASS, and `iro doctor` must time Laya.
   - Record the machine's speed next to the three laptops'.
2. **The vision benchmark's consensus (the user's open request, as it stood then; it is agreed and adopted):**
   - Question 4 of section 7 in `docs/VISION_BENCH.md` is answered: yes (2026-11-12). The four fixes
     before the Pi run were made and reviewed on 2026-11-13 (section 5):
     - Linux peak memory from `VmHWM`;
     - C5's int8 stem kept in float, rebuilt and rerun;
     - real-time end-to-end rows at 30 fps;
     - the small fixes, including the Pi's real clock and a throttling flag.
   - Also on 2026-11-13, with the user's yes:
     - the WIDER rerun of YuNet 0.7 and RetinaFace 0.7 with recall by attribute (section 2): close at
       320 px, RetinaFace clearly ahead on turned faces only at 640 px;
     - real-time rows with question 2's settings in full, the person check included on 1 thread
       (section 5).
   - The Pi run is done (2026-11-13), and the user answered questions 1–3 that day, settling question 3
     as 3b on 2026-11-14 (section 7).
   - Commit only when asked.
   - Codex never reviewed the vision benchmark's code (`codex-review.md`). Now that Codex can read the repo once its
     sandbox is on, `/codex:review --base iro-autonomy-handoff` would cover that code, together with the companion
     work, which had its own `/codex:review`. Ask the user first.
3. **The Pi run is done.** It ran on IRO on 2026-11-13, with the results in
   `bench/vision-bench-2026-11-12/pi-2026-11-13/` and the setup in `pi-setup-2026-11-13/`. It was committed to
   `iro-vision-bench`, then merged into this branch. Section 5 of `docs/VISION_BENCH.md` is now the runbook as
   it was run.
   - **A rerun** with a fan and the 27 W supply would show an unthrottled Pi 5. So would one in IRO's
     installer venv, once that exists. Ask first.
   - **IRO's real camera settings** are still to be read. If they change the face widths, rerun what they
     affect.
   - **Keep the remote branches up to date** (the user, 2026-11-13): commit benchmark work to
     `iro-vision-bench`, push, then merge it into this branch and push.
4. **The milestone branch is this one, `iro-companion`** (made 2026-11-13), for IRO as a companion (the
   user's roadmap is in `requests/`).
   - **Done on 2026-11-27, in `3e92563` and `45c5571`:** the agreed settings in two new IRO profiles (the user's 2a;
     the laptop profiles are unchanged), the person check in its own thread, the installer's MediaPipe advice
     removed, and pip's OpenCV 5.0.0.93 pinned. See "Where things stand".
   - A detection-rate limiter is optional for later; the user chose `camera.fps=15` instead.
   - Much of the roadmap's steps 1, 3 and 4 already exists in `iro-autonomy/`, unverified on the
     robot; its safety step (2) and mobility step (6) do not.
5. **Known issues 2-4** above, when the user asks.
6. **Record a labelled clip:** the user acts emotions on purpose in front of a webcam, noting when.
   Use `python -m edgewatch emotion record --source 0 --seconds 60`, then `iro laya-bench`. Ask
   before turning on any camera. This replaces the photo video, and adds labels to score both
   emotion models and Laya. A clip like it, from IRO's own camera, would also be the colour test set
   the vision benchmark lacks.
7. **On IRO:**
   - first step B (the installer against the IRO rules), then install, run `iro doctor`, and fix `backend/pi.py` against the real `~/pi` signatures;
   - calibrate tracking signs, voice direction and `head_deg_per_s`;
   - measure Laya on the Pi 5.
8. **Collect operator data:** run teleop sessions with the decider logging, then fine-tune Laya on
   the operator's choices where PyTorch works (it did on the second laptop). That is the path to
   Laya choosing from all 25 scenes, which the user asked about.
9. **Offered, not started:**
   - move face tracking into the body service;
   - an idle "alive" layer (glances and small sounds while nobody interacts);
   - SFace face identity, so IRO knows people;
   - an outcome log with a contextual bandit;
   - phase 4 safety sensors (wheel-drop, front ToF) before ever allowing the agent to drive.

## How the user wants to work

These held on all three laptops (confirmed again on 2026-11-10). Confirm with the user that they still
hold.

- Commit or push only when asked. Each new direction gets a new branch.
- Measure before claiming, and write the conditions next to the numbers.
- Don't switch on the user's webcam or microphone without asking.
- Safety defaults stay on unless the user asks:
  - `arbiter.allow_agent_drive = false` until IRO has safety sensors;
  - stop is always allowed;
  - teleop always wins.
- The control API stays on 127.0.0.1.
- Secrets never go in git. The webhook secret lives in `~/.config/iro/webhook_secret`, written by
  the installer.
- The repo stays private: `handoff/assets/` holds unlicensed weights and footage of people.
- Python, YAML, shell and TOML files use LF line endings.
- Never work around security policies. Stop only processes you started.
- Ask before any single download over 2 GB, or when disk or network looks tight.
- Wait for a go-ahead before long benchmarks or big changes.
- On IRO, develop only in `~/pi_prithiveen`, and leave `~/pi`, `~/pi2`, `~/robot-venv`, the firmware
  and the services alone (asked on 2026-11-13).
- Git on IRO is allowed since 2026-11-29 (it was "no git on IRO" from 2026-11-13). The laptop feeds it with
  `git push`, commits are made only on the laptop, and nobody runs checkout, stash or reset in IRO's checkout.
- Stop and tell the user before edgewatch runs on IRO's camera. IRO's mics stay off unless the user agrees.
- Only short runs on IRO until the user fits a cooler. Lift IRO's head before a camera-only run: the camera is on
  the head, which rests tucked inside the shell.
- When a session ends, hand off through the repo, as this file does (asked on 2026-11-11). The next
  session may be on another machine, with no memory of this one.
- **Use the superpowers skills where they apply** (asked on 2026-11-27):
  - brainstorming, then a design, then the user's approval;
  - a step-by-step plan, then the user's approval;
  - subagent-driven execution;
  - verification before any claim.

  Use Codex's reviews where they help. The user asked for `/codex:adversarial-review` (they typed "/codex:a"); Claude
  ran it on designs and plans, and also ran `/codex:review` on code.
- **On a temporary Windows profile, push before every sign-out** (answer 1b, 2026-11-27).
- **Every agent runs on Opus 5.5** (2026-11-29). Use Codex's adversarial review wherever necessary. Claude can't
  start it, so give the user the exact `/codex:adversarial-review --background --base <commit> <focus>` line to
  type.
- **For the bring-up, the user asked for no approval stops** (2026-11-29). Claude decided by recommendation and
  wrote every choice down with its options. For new work, ask the user how they want it run.
