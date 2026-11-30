# IRO bring-up: the installer under the IRO rules, Laya, the camera, and short acceptance runs

**Date:** 2026-11-29, on the third laptop.

**Authority:** the user's request of 2026-11-29 (`handoff/requests/2026-11-29-iro-bringup.md`). It approves next steps A-D,
git on IRO, Laya on IRO and opening IRO's camera. It also asks Claude to decide by recommendation, with no stops for
approval, and to document every choice.

**Format:** each decision below lists its options, with the chosen one marked **(recommended)**, why, and what it
costs if wrong. The user can overturn any of them. Decisions taken while the work runs go in
`handoff/iro-bringup-rulings.md`.

## Why

IRO's eyes (edgewatch) and body (iro-autonomy) have only run on laptops. The user wants three things:
- IRO running edgewatch on its own camera, with the live dashboard they used with the laptop's webcam on
  `local-cpu-emotion-fer`: video, faces, emotions and predictions;
- then a short acceptance run with the body and Laya;
- all of it without disturbing the robot's working setup, which the teleop still uses.

## What exists

**On the laptop, branch `iro-companion` at `ebaef18`:**
- what's done: the two IRO profiles, the person check, the camera cap and the installer guard;
- what `iro-autonomy/scripts/install_pi.sh` still does that the rules forbid:
  - it defaults to `PI_DIR=~/pi` and installs into `~/robot-venv`;
  - it runs `sudo apt install -y python3-venv`;
  - it pulls an Ollama model;
  - it writes units that never name the robot folder, so the body service imports `~/pi`'s drivers;
- `configs/iro.toml` has `speech.enabled = true`, which opens IRO's mics through `~/pi`'s Listener.

**On IRO, as of 2026-11-13 (`iro-robot/README.md`):**
- the code:
  - `~/pi`, the working teleop, untouched;
  - `~/pi2`;
  - `~/pi_prithiveen`, the development copy, with `vision-bench/` inside;
- the venvs:
  - `~/robot-venv`, made with `--system-site-packages`, which adds vosk 0.3.45, srt, websockets and cffi;
  - `~/esptool-venv`;
- the tools: git 2.47, rsync and gcc, but no tmux;
- power: a phone charger and no cooler. Under full load it reached 81 °C within 8 s, and it throttles.

**On this laptop:**
- **SSH:** no key for IRO until today; a new one is made (D18).
- **Tools:** Windows OpenSSH (`ssh`, `scp`, `sftp`, `ssh-keygen`), Git's OpenSSH and Python, but no rsync.
- **The repo:** git objects are 46 MB, excluding Git LFS.

## Goals

1. **Step B:** the installer follows the IRO rules:
   - a new venv, pointed at `~/pi_prithiveen`;
   - nothing existing touched;
   - no `sudo`;
   - the mics and the agent off unless asked for.
2. **Git on IRO,** fed from the laptop.
3. **Laya on IRO:** the int8 model the decider uses.
4. **Step C:** IRO's camera modes, and the frame rate it really delivers at 640×480.
5. **The demo:** edgewatch on IRO's camera, with the dashboard open on the laptop.
6. **Step D:** short acceptance runs, measured with their conditions.
7. **The backup:** an untouched copy of `~/pi` in the repo before any change on IRO.

## Non-goals

- driving, since no scene uses the wheels (`scenes.py`: "Wheels are NOT used here");
- the ZeroClaw agent and Ollama;
- speech and sound direction, which need the mics;
- firmware and flashing;
- starting at boot (`enable`, `linger`);
- the 30-minute acceptance run, which waits for the cooler;
- tuning the tracking signs or the decider's menus.

## Anti-goals (each would be a failure even if everything else works)

- any change to `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv`, the firmware or an existing service;
- opening IRO's microphones;
- running edgewatch on IRO's camera before the user has been told;
- a GitHub credential on IRO;
- a long hot run.

## Constraints

- **The user's rules:**
  - commit on the laptop; the companion work is kept up to date on the remote;
  - LF line endings;
  - no secrets in git, and a private repo;
  - the control API and the dashboard stay on 127.0.0.1;
  - safety defaults: no agent driving, stop always allowed, teleop always wins;
  - one program at a time owns the boards, the camera, the audio card and port 8080.
- **Tests** need no hardware. `python -m pytest` runs with no extra `-q`, and the two suites run one after the
  other.
- **iro-autonomy** stays standard-library only.

## Decisions

### D1. Where the new things live on IRO

- a. **(recommended)** Under `~/pi_prithiveen`:
  - the edgewatch checkout at `~/pi_prithiveen/edgewatch`, with its venv in `.venv` there;
  - the robot venv at `~/pi_prithiveen/.venv`;
  - run reports in `~/pi_prithiveen/runs/`.

  It follows the rule to develop only in `~/pi_prithiveen`, and it gives one folder to inspect or remove.
- b. `~/edgewatch`, the installer's old fallback. It sits outside the development folder.
- c. Make `~/pi_prithiveen` itself the git checkout. The repo's root is edgewatch, not the robot code, so this needs a
  different layout.

**Cost if wrong:** the paths move. Only the units name them, and the installer renders those.

### D2. The robot venv (the one the body service runs in)

- a. **(recommended)** A new `~/pi_prithiveen/.venv`, made like `~/robot-venv`:
  - `python3 -m venv --system-site-packages`, so it sees numpy, pyserial and picamera2 from apt;
  - plus exactly the packages `~/robot-venv` adds itself, read with `~/robot-venv/bin/python -m pip freeze --local`
    (read-only) and installed with pip;
  - then `iro`.

  The `~/pi_prithiveen` drivers then find what they found before.
- b. A bare venv with only `iro`. An import in the drivers could fail, for example `websockets` or `cffi`.
- c. Install into `~/robot-venv`. The user forbade it.

**Cost if wrong:** a missing package shows up in `iro doctor`, and the fix is a `pip install` into the new venv.

### D3. How the code reaches IRO (git is allowed now)

- a. **(recommended)** Git on IRO, fed from the laptop:
  - the first copy is a `git bundle` of `iro-companion` (about 46 MB), sent resumably (D5) and cloned into
    `~/pi_prithiveen/edgewatch`;
  - after that, `git push iro iro-companion` over SSH, with `receive.denyCurrentBranch=updateInstead`;
  - commits are still made only on the laptop.

  Git on IRO shows any drift (`git status`), updates are small, and IRO needs no GitHub credential.
- b. Clone from GitHub on IRO with a deploy key. That puts a credential on the robot, and the hotspot resets long
  GitHub transfers (2026-11-13).
- c. `git archive` plus tar, as before. It has no history and no drift check, and it is what the user just relaxed.

**Cost if wrong:** a bundle on a flaky link is resent, and pushes need `GIT_LFS_SKIP_PUSH=1` (D4).

### D4. The model files on IRO

- a. **(recommended)** The IRO checkout leaves `models/` out (a sparse checkout, `/*` and `!/models/`), and
  `.git/info/exclude` ignores it there. Then only the files IRO needs are copied into `models/` with D5's
  sha256-checked transfer:
  - YuNet;
  - FER-Plus;
  - deepface's ONNX (both emotion models, so `IRO_EMOTION=deepface` works without another copy);
  - YOLOv8n 320;
  - Laya's int8 files;
  - RetinaFace, the agreed fallback detector. It was added at the task review on 2026-11-29: `configs/iro_deepface.yaml`
    tells the user to copy it, and without it a switch to the fallback stops `iro-perception`.

  That is about 0.8 GB. The checkout also sets `sparse.expectFilesOutsideOfPatterns=true`. It was added at the final
  review: git 2.36 and later (IRO has 2.47) clear the skip-worktree mark of a file left out by the sparse checkout
  once that file is present. The real models would then differ from their Git LFS pointers:
  - without git-lfs on IRO, `git status` shows them as changed, and every push is refused;
  - with git-lfs, the push goes through, but it deletes them.

  With the setting, git leaves `models/` alone, `git status` stays clean, and pushes with `updateInstead` stay
  possible. A scratch repo checked both cases on 2026-11-30. Nothing that rewrites files (`checkout`, `stash`, `reset`)
  is run in that checkout, and a push never updates a model: a changed model is copied again with D5.
- b. Git LFS on IRO, pulling from GitHub. That needs a system package and a credential, uses the 10 GiB a month of LFS
  downloads, and runs into the hotspot's resets.
- c. Copy all of `models/` (3.26 GB). Most of it IRO never uses.

**Cost if wrong:** a model is missing, which `install_pi.sh`'s model checks catch before any unit is written.

### D5. Moving big files over a flaky link

- a. **(recommended)** A small laptop helper, `iro-autonomy/scripts/iro_send.py` (standard library), that:
  - uploads to `<file>.part` with `sftp`'s `put`, then `reput` after a drop, retrying until the sizes match;
  - compares sha256 on both ends;
  - only then renames the file into place.

  `sftp` resumes, the laptop has no rsync, and Git Bash's coreutils are partly blocked here.
- b. `scp` in a loop. It can't resume, so a reset at 90% sends everything again.
- c. Split the file into chunks and `cat` them on IRO. That is more code than `reput` and does the same thing.

**Cost if wrong:** a slow copy, and a wrong file never lands because of the sha256 check.

### D6. Installing Laya on IRO

- a. **(recommended)** Copy the laptop's converted int8 files with D5:
  - `models/laya/en/model_int8.onnx` (780 MB);
  - `tokenizer.json`, `tokenizer_config.json` and `rl_agent_config.json`.

  Then check them on IRO with `iro doctor`, which times one decision. The laptop's files passed `laya check` (PASS
  12/12) on 2026-11-27.
- b. `laya install` on IRO. It downloads the checkpoint, then converts and quantizes on a 4 GB Pi with no cooler:
  minutes of full load, a risk of running out of memory, and heat the user wants avoided.

The installer stops running `laya install` by itself. It checks Laya's four files (missing, empty or an LFS pointer)
and warns; `IRO_LAYA_INSTALL=1` runs `laya install` on a machine where that makes sense.

**Cost if wrong:** IRO's decider falls back to the reflex table, as it already does when Laya can't start.

### D7. `sudo` in the installer

- a. **(recommended)** No `sudo` at all. The installer creates its venvs with `python3 -m venv`. If that fails, it
  stops and prints `sudo apt install python3-venv` for the user to run. IRO already has working venvs, so this
  shouldn't happen.
- b. Keep `sudo apt install -y python3-venv`. That is a system-wide change, and it can upgrade an installed package.

**Cost if wrong:** one extra command for the user on a machine without `python3-venv`.

### D8. Protecting the existing setup

- a. **(recommended)** The installer refuses to use `~/pi`, `~/pi2`, `~/robot-venv` or `~/esptool-venv`, or anything
  inside them, as `PI_DIR`, `ROBOT_VENV` or `EDGEWATCH`. Paths are compared by folder, so `~/pi_prithiveen` passes.
  There is no override, because the rule has no exceptions.
- b. Rely on the documentation. A typo or an old habit (`PI_DIR=~/pi`) would break the rule.

**Cost if wrong:** someone who really wants `~/pi` must edit the script.

### D9. The microphones

- a. **(recommended)** `configs/iro.toml` gets `speech.enabled = false`. `sound_direction.enabled` is already false.
  `IRO_MICS=1` at install renders `--set speech.enabled=true` into the body unit. So the mics open only when someone
  asks for them.
- b. The unit always renders `speech.enabled=false`, and `iro.toml` stays as it is. A hand-run `python -m iro body` on
  IRO would still open the mics.
- c. Leave speech on. That opens the mics without the user's OK.

**Cost if wrong:** speech has to be switched on deliberately. The sim backend never used the mics anyway.

### D10. The agent (ZeroClaw and Ollama)

- a. **(recommended)** Skipped unless `IRO_AGENT=1`. Without it:
  - no ZeroClaw config, workspace or `ollama pull`;
  - no `iro-agent` unit;
  - the body unit runs `body --no-agent`.

  An LLM on a 4 GB Pi with no cooler conflicts with the short runs, and the model download can pass 2 GB.
- b. Install it as before.

**Cost if wrong:** one re-run with `IRO_AGENT=1`.

### D11. Where the body looks for the robot code

- a. **(recommended)**
  - The body unit renders `--set 'backend.pi_dir="<PI_DIR>"'`.
  - `iro.toml`'s default `backend.pi_dir` becomes `~/pi_prithiveen`, and `decider.edgewatch_dir` becomes
    `~/pi_prithiveen/edgewatch`.

  A hand-run command on IRO then never imports `~/pi`. Importing from `~/pi` would also write `__pycache__/` into it,
  which is a change to `~/pi`. The laptop keeps passing `--set 'decider.edgewatch_dir=".."'`, as its docs say.
- b. Render it into the unit only. Hand-run `iro doctor` and `iro body` on IRO would then still default to `~/pi`.

**Cost if wrong:** none on the laptop, since the sim backend ignores `pi_dir`.

### D12. Config, data and units

- a. **(recommended)** Keep `~/.config/iro/` (the secret and `iro.env`), `~/.local/share/iro/` (the decisions log)
  and user units in `~/.config/systemd/user/`.
  - All of them are new, named `iro`, and don't touch an existing setup.
  - The units are not enabled at boot.
  - The installer prints an exact uninstall list.
- b. Move all of it under `~/pi_prithiveen`. That needs path changes across iro-autonomy and its units, which is more
  risk on the day the robot first runs it.

**Cost if wrong:** a few files outside `~/pi_prithiveen`, all listed and easy to remove.

### D13. The backup of `~/pi`

- a. **(recommended)** Add `iro-robot/pi/` to the repo now:
  - it is a copy of `iro-robot/pi_prithiveen/` at `5d296f5`, which was byte-identical to IRO's `~/pi` on 2026-11-13
    and hasn't changed since;
  - the copy is made with `git read-tree --prefix`, so blobs are shared and the exec bits kept;
  - before anything changes on IRO, it is checked against the live `~/pi` with sha256. If `~/pi` changed since, the
    backup is refreshed from IRO first.
- b. Fetch `~/pi` from IRO tomorrow and commit that. It is a bigger transfer from IRO, the direction that dropped on
  2026-11-13.
- c. No separate copy. `pi_prithiveen/` will diverge once development starts, so there would be no untouched copy
  left.

**Cost if wrong:** none. The check against IRO decides.

### D14. Step C: reading the camera's modes

- a. **(recommended)**
  - `v4l2-ctl --list-devices`, `--list-formats-ext` and `--list-ctrls`, if `v4l2-ctl` is there. These are read-only
    queries.
  - If it isn't, a few lines of OpenCV in the edgewatch venv instead, with no apt install.
  - Then 10 s at 640×480 to count the frames the camera really delivers, discarding them and saving nothing.
- b. Install `v4l-utils` with apt. That is a system change.

**Cost if wrong:** less detail about the camera's controls.

### D15. The dashboard

- a. **(recommended)** edgewatch's dashboard stays on IRO's 127.0.0.1:8765. The laptop reaches it through
  `ssh -N -L 8765:127.0.0.1:8765 iro`, and the browser opens http://127.0.0.1:8765/. That is the same dashboard as on
  the laptop: stream, faces, emotion timeline and predictions.
- b. Bind it to 0.0.0.0. Anyone on the network or the hotspot could then watch IRO's camera.

**Cost if wrong:** none.

### D16. Step D, kept short

- a. **(recommended)** Runs of 2 minutes by default (`--seconds`), after a 20 s warm-up that isn't scored.
  - Temperature, ARM clock and throttle flags are logged every second.
  - A guard stops the services at 85 °C, where the Pi 5 throttles hard.
  - The pass criteria are the design's:
    - delivered fps 15 ± 10%;
    - frame age p95 under 0.2 s;
    - person-result age at most 1.0 s;
    - no frames lost: Δ`dropped` for a video file, Δ`late` for a live camera. `late` was added to edgewatch's `/state`
      at the task review: a live frame that arrives more than 1.5 camera periods after the previous one, whether
      the camera or the processing was slow;
    - peak memory and CPU share recorded.
  - The 30-minute run waits for the cooler.
- b. The 30-minute run now. The user said short runs only.
- c. Stop at 80 °C, the soft limit. On 2026-11-13 IRO reached 81 °C in 8 s, so most runs would end before they
  measure anything.

**Cost if wrong:** a run ends at the guard. The report says so, and the Pi protects itself anyway.

### D17. Step D's tool

- a. **(recommended)** A new `python -m iro acceptance` command (standard library), testable with fakes. It:
  - starts the user units;
  - polls `/state` twice a second;
  - reads temperature and clock from sysfs, and the throttle flags from `vcgencmd`;
  - reads the services' peak memory and CPU from `/proc`;
  - enforces the guard;
  - writes `report.json`, `README.md` and the raw samples;
  - always stops the units it started.

  The task reviews (2026-11-29) added the following:
  - **Refusing to start:** the tool starts nothing when IRO is already at `--max-temp` or its temperature can't be
    read. Three unreadable readings in a row count as a guard stop.
  - **Signals:** SIGTERM and SIGHUP end the run as cleanly as Ctrl+C. A dropped SSH session sends neither: sshd
    signals only a session with a terminal, and the tool runs over `ssh` with no `-t`. So after a drop the run goes on
    to its planned end, with the guard on, then stops the units.
  - **A backstop:** a transient `systemd-run --user` timer stops the units even if the tool itself dies. It is
    cancelled only when every stop is confirmed.
  - **Checked stops:** every stop is confirmed with `is-active`. A unit started through `Wants=` is caught too.
  - **Per-unit totals:** memory and CPU come from each unit's cgroup, so Laya's child process is counted.
  - **Fuller conditions:** the report carries the flags, the power reading, `--note` and the units' state before the
    run. Its headline follows the return code, so a run the guard cut short never reads as PASS.

  The final review (2026-11-30) added the following:
  - **One run at a time:** the tool starts nothing, and arms nothing, while another `iro acceptance` process is alive
    (it reads `/proc`). It returns 3.
  - **A dead run's backstop:** a backstop timer whose run has ended would fire during the next run. So the next run
    first does its job: it stops the units the timer lists, then cancels it, and the report records both. If a stop
    can't be confirmed, the timer stays armed and nothing starts.

  The same command serves the 30-minute run after the cooler.
- b. A one-off script in `handoff/bench/`. It can't be reused, and it has no tests.

### D18. Frame age

- a. **(recommended)** edgewatch's `/state` gains `frame_wall`, the wall-clock time the current frame was read from
  the camera. `camera.Frame` already carries it (`wall`, taken when `read()` returns the frame). Frame age is then
  `now_wall - frame_wall`. It is not the capture time: a frame that waited in the camera's V4L2 buffer is older than
  that, and the acceptance report says so.
- b. Estimate it from `t`. `t` counts from the first frame, and `/state` has no start time to anchor it.

### D19. The body's backend during step D

- a. **(recommended)** `pi`, the real eyes, head and sounds, but only after `iro doctor` passes on IRO. Doctor only
  imports and reads; it never opens a serial port or the camera. If doctor finds a mismatch, `backend/pi.py` is
  fixed first, on the laptop, and pushed. Scenes never use the wheels.

  "Passes" means no FAIL in doctor's "body (backend pi)" and "decider (Laya)" sections, and each signature it prints
  compared by eye with `backend/pi.py`'s calls. Doctor's "ok" for a driver means only that its methods exist. Doctor
  itself exits 1 at that point, because `iro-perception` isn't running yet (the runbook, step 7).
- b. `sim`. Safer still, but IRO wouldn't visibly respond, and that response is what the user wants to see.

**Cost if wrong:** the head may turn the wrong way (`tracking.head_sign` isn't calibrated). That is cosmetic.

### D20. The SSH key

- a. **(recommended)** A new ed25519 key on this laptop, `~/.ssh/iro_ed25519`, with no passphrase, used only for IRO.
  - The second laptop's key isn't on this machine and was never in git.
  - The user authorizes it through Raspberry Pi Connect, with `iro-robot/README.md`'s self-checking paste.
  - Its fingerprint is `SHA256:EckT4//+LqvOH7r9v4MAcUDZqcEnyH7ye1ko7/XRITc`.
- b. A key with a passphrase. Claude can't type it, and Windows' ssh-agent service isn't set up here.

**Cost if wrong:** the key can be removed from IRO's `authorized_keys` at any time.

### D21. Commits

- a. **(recommended)** Commit the companion work on `iro-companion`, and push after each milestone that passes its
  tests and review. The user's standing rule asks to keep the remote branches up to date for the companion work,
  and this machine's profile is temporary.
- b. Commit only at the end. A lost laptop session would lose the day.

## The one stop

Before `iro-perception`, or any edgewatch run, opens IRO's camera, Claude stops and tells the user, then waits for
them. Everything before that runs without stops: connecting, the backup check, git, the models, the installer,
`iro doctor`, Laya's check and step C's mode reading. Everything after their word does too: the demo with the dashboard,
then step D.

## Tomorrow's order

The exact commands are in `handoff/iro-bringup-runbook.md`.

1. **Connect.** The user pastes the key line into Pi Connect. Claude then checks IRO's host key against
   `SHA256:ieA0kFTCUndVWpd7vtVVvtBsGz1b/xvBs/nSaVTQwNc`.
2. **Survey, read-only:**
   - whether `~/pi`'s programs are running, and the processes holding the camera, the boards and port 8080;
   - temperature, throttle flags, disk and memory;
   - `~/robot-venv`'s local packages;
   - the user units;
   - `v4l2-ctl`, and the camera's `/dev/v4l/by-id` name.
3. **Check the backup:** sha256 of `~/pi` against `iro-robot/pi/`.
4. **Git:** the bundle, a sparse clone into `~/pi_prithiveen/edgewatch` and `updateInstead`.
5. **The models,** with D5.
6. **The installer:** `IRO_EMOTION=fer ~/pi_prithiveen/edgewatch/iro-autonomy/scripts/install_pi.sh`.
7. **Check it:** `iro doctor`, and fix `backend/pi.py` if needed. Laya is timed here.
8. **Step C:** the camera's modes and delivered fps.
9. **STOP:** tell the user before edgewatch runs on IRO's camera.
10. **After their word:**
    - the demo, with `iro-perception` and the SSH tunnel, opened in the laptop's browser;
    - then step D, with `python -m iro acceptance --seconds 120`, perception and body.
11. **Results:** copy the reports back to `handoff/bench/iro-bringup-2026-11-30/` (dated by the day they ran), write
    them up, commit and push.

## Tests (laptop, no hardware)

- **The installer:**
  - the protected-path guard, by case;
  - no `sudo` runs (the existing PATH tripwire, plus a static check);
  - Laya's file check;
  - the units' rendering of `pi_dir`, `--no-agent` and speech;
  - `iro.toml`'s defaults.
- **edgewatch:** `frame_wall` in `/state` matches the delivered frame.
- **`iro acceptance`:** the metrics and criteria from fake samples, the guard stopping the units, and the units stopped
  at the end and on an error. Since the final review: one run at a time, and a dead run's backstop done first.
- **`iro_send.py`:** resume after a drop, a sha256 mismatch, and `.part` renamed only when it matches. Since the final
  review: a local Git LFS pointer is refused before anything is sent.

## Left to the builder

- the names of internal helpers;
- how the tests fake `systemctl`, `/proc`, sysfs and `sftp`;
- the wording of messages, in the repo's plain style.
