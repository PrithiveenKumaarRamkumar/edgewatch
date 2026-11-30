# IRO bring-up (laptop side) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** get everything ready on the laptop, so that tomorrow IRO can be installed and run under the user's rules:
- the `~/pi` backup;
- the installer (step B);
- `frame_wall`;
- the acceptance tool;
- the transfer helper.

**Architecture:** the work is mostly iro-autonomy:
- `install_pi.sh` and `install_checks.sh`, the units and `configs/iro.toml`;
- a new `acceptance` command;
- a laptop-side `scripts/iro_send.py`.

On the edgewatch side, `/state` gains one field. The repo gets `iro-robot/pi/`.

**Tech Stack:** bash (the installer); Python 3.11+, standard library only (iro-autonomy); edgewatch (Python, numpy); pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-iro-bringup-design.md`. Its decisions D1-D21 are binding, and each task
names the ones it implements.

## Global Constraints

- **iro-autonomy** is standard-library only, on Python 3.11+.
- **Line endings are LF.** `.gitattributes` forces LF for `*.py`, `*.yaml`, `*.sh` and `iro-robot/**`.
- **Tests:**
  - they need no hardware, camera, microphone or network;
  - run them with `python -m pytest`, without `-q`, since `addopts` already sets it;
  - edgewatch runs from the repo root with `.venv/Scripts/python -m pytest`;
  - iro-autonomy runs from `iro-autonomy/` with `.venv/Scripts/python -m pytest`;
  - never run the two suites at the same time: this laptop runs out of memory.
- **No script may run `sudo`.** Nothing may write to `~/pi`, `~/pi2`, `~/robot-venv` or `~/esptool-venv` (spec D7, D8).
- **Unchanged:**
  - the control API and the dashboard stay on 127.0.0.1;
  - `arbiter.allow_agent_drive = false`, stop always allowed, and teleop always wins.
- **On this machine:**
  - Git Bash's `sort`, `timeout` and `tar` are blocked; `realpath`, `stat`, `mktemp`, `sha256sum` and `grep` work;
  - run Python as `python -m` or `.venv/Scripts/python`;
  - put `MSYS_NO_PATHCONV=1` before git commands with `ref:path` arguments.
- **Docs and messages** use the repo's plain style: short sentences, lists, no jargon.
- **Commits:**
  - each task ends with one commit on `iro-companion`, ending with
    `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`;
  - don't push.

## Review Focus

1. **`protected_path_check` comparing paths as strings.**
   - `~/pi_prithiveen`, `~/pi2x` and `~/robot-venv2` must pass.
   - `~/pi`, `~/pi/`, `~/pi/sub`, `~/./pi` and `~/pi2/x` must fail.
   - Paths are normalised with `realpath -m`, then compared by folder.
2. **`iro acceptance` leaving services running.** Every exit path must stop the units it started: normal end, overheat,
   an exception, Ctrl+C, and `/state` disappearing.
3. **The body unit's ExecStart with empty placeholders.** It must still parse, keep `decider.edgewatch_dir` and
   `backend.pi_dir` quoted, and have exactly one `body`.
4. **`iro_send.py` on Windows paths.** The sftp batch file quotes paths with backslashes. A remote `.part` larger than
   the local file restarts from zero, and a sha256 mismatch never renames the file.
5. **The new `iro.toml` defaults** (`speech.enabled = false`, `backend.pi_dir`, `decider.edgewatch_dir`). Laptop tests
   and docs that assumed the old values must be found and updated, not silenced.

---

### Task 1: The backup of `~/pi`, and the rules on IRO (spec D13)

**Files:**
- Create: `iro-robot/pi/` (a tree copy of `iro-robot/pi_prithiveen/` at `5d296f5`)
- Modify: `iro-robot/README.md`

**Interfaces:**
- Produces: the folder `iro-robot/pi/`, which Task 6's runbook checks against IRO with sha256.

- [ ] **Step 1: confirm the source is unchanged since 2026-11-13.**
  - Run: `git log --format=%h -- iro-robot/pi_prithiveen`.
  - Expected: only `5d296f5`.
- [ ] **Step 2: make the copy.**
  - Run `MSYS_NO_PATHCONV=1 git read-tree --prefix=iro-robot/pi/ -u HEAD:iro-robot/pi_prithiveen` from the repo root.
  - Expected: 228 files under `iro-robot/pi/`, staged.
  - `git diff --cached --stat` shows only additions.
  - `git ls-files -s iro-robot/pi | grep -c ^100755` equals the same count for `iro-robot/pi_prithiveen` (2).
- [ ] **Step 3: check the copy.**
  - `git rev-parse HEAD:iro-robot/pi_prithiveen` must equal the tree of the staged `iro-robot/pi` (`git write-tree --prefix=iro-robot/pi/`).
- [ ] **Step 4: update `iro-robot/README.md`.**
  - **The table:** add a `pi/` row, `~/pi`, "**An untouched backup** of the working teleop (Vaidehi's version), copied
    from `pi_prithiveen/` at `5d296f5`, which was byte-identical to `~/pi` on 2026-11-13. Checked against IRO's `~/pi`
    with sha256 before any change on IRO; never edited."
  - **"The user's rules on IRO",** updated from 2026-11-29:
    - git may be set up on IRO, but commits are made on the laptop;
    - the camera may be opened for step C;
    - Claude stops and tells the user before edgewatch runs on IRO's camera;
    - the mics still need the user's OK;
    - the rest is unchanged.
  - **"Moving changes without git on IRO":** rename it "Moving changes". Keep the tar recipes for `pi_prithiveen/`,
    and add one line pointing to `handoff/iro-bringup-runbook.md` for the edgewatch checkout that git feeds.
  - **"Untouched, and what was left out":** name `pi/` alongside the other two folders.
- [ ] **Step 5: run iro-autonomy's tests.** None should change: 126 passed.
- [ ] **Step 6: commit.** Message: "A backup of IRO's ~/pi in the repo, and the rules on IRO as of 2026-11-29".

### Task 2: The installer under the IRO rules (spec D1, D2, D6-D12)

**Files:**
- Modify: `iro-autonomy/scripts/install_pi.sh`, `iro-autonomy/scripts/install_checks.sh`
- Modify: `iro-autonomy/systemd/iro-body.service`, `iro-autonomy/configs/iro.toml`
- Modify: `iro-autonomy/README.md` (the install section), `iro-autonomy/tests/test_install.py`, `iro-autonomy/tests/test_units.py`
- Possibly modify: other tests or docs that relied on the old `iro.toml` defaults (Review Focus 5)

**Interfaces:**
- Consumes: the existing `install_checks.sh` functions, `iro_env_check`, `effective_profile` and `model_check`, unchanged.
- Produces:
  - **New `install_checks.sh` functions** (bash, `source`d):
    - `protected_path_check LABEL PATH`: returns 0, or prints `   error: LABEL is PATH, which is inside the setup the user keeps untouched (~/pi, ~/pi2, ~/robot-venv, ~/esptool-venv)` and returns 1;
    - `laya_check EDGEWATCH_DIR`: returns 0 when the four Laya files are real. Otherwise it prints one line per bad file, `   missing:`, `   empty:` or `   Git LFS pointer, not the file:`, followed by the path, and returns 1;
    - `make_venv DIR [--system-site-packages]`: runs `python3 -m venv`. On failure it prints `   python3 -m venv failed: install python3-venv yourself (sudo apt install python3-venv), then run this again` and returns 1.
  - **The installer's environment:**
    - `PI_DIR` defaults to `$HOME/pi_prithiveen`;
    - `ROBOT_VENV` defaults to `$PI_DIR/.venv`;
    - `EDGEWATCH`: the checkout the script sits in, else `$PI_DIR/edgewatch`;
    - opt-ins: `IRO_MICS=1`, `IRO_AGENT=1` and `IRO_LAYA_INSTALL=1`;
    - unchanged: `IRO_EMOTION` and `IRO_MODEL`.
  - **`iro-body.service`'s ExecStart:**
    `@ROBOT_PYTHON@ -m iro --config @IRO_HOME@/configs/iro.toml --set 'decider.edgewatch_dir="@EDGEWATCH@"' --set 'backend.pi_dir="@PI_DIR@"' @IRO_SET@ body @BODY_FLAGS@`.
    - `@IRO_SET@` is `--set speech.enabled=true` with `IRO_MICS=1`, else empty.
    - `@BODY_FLAGS@` is empty with `IRO_AGENT=1`, else `--no-agent`.
  - **`iro.toml`:**
    - `backend.pi_dir = "~/pi_prithiveen"`;
    - `decider.edgewatch_dir = "~/pi_prithiveen/edgewatch"`;
    - `speech.enabled = false`, with the comment "opens IRO's mics through ~/pi's Listener: only with the user's OK (install with IRO_MICS=1)".

- [ ] **Step 1: write the failing tests** in `test_install.py`, using its existing bash runner and PATH tripwire.
  - `test_protected_path_check`: for `HOME=/home/u`:
    - fail: `/home/u/pi`, `/home/u/pi/`, `/home/u/pi/x`, `/home/u/./pi`, `/home/u/pi2/x`, `/home/u/robot-venv` and `/home/u/esptool-venv/bin`;
    - pass: `/home/u/pi_prithiveen`, `/home/u/pi_prithiveen/.venv`, `/home/u/pi2x` and `/home/u/robot-venv2`.
  - `test_laya_check`: in a temp edgewatch folder, four cases:
    - all four files real (more than 200 bytes, not a pointer);
    - `model_int8.onnx` missing;
    - `tokenizer.json` empty;
    - `model_int8.onnx` starting `version https://git-lfs.github.com/spec/v1`.

    Assert the return code and the line printed.
  - `test_make_venv_no_sudo`: with `python3` faked to exit 1, `make_venv` returns 1 and prints the message above, and no tripwire fires.
  - `test_installer_runs_no_sudo`: a static check that no line of `install_pi.sh` or `install_checks.sh` runs `sudo` as a command. `sudo` may appear only inside quoted text that is printed (`echo`, `printf`, `warn`, or a heredoc).
  - `test_installer_refuses_pi`: run `install_pi.sh` with `PI_DIR=$HOME/pi` in a fake HOME. It exits non-zero before step 1, and nothing is created under the fake HOME.
- [ ] **Step 2: write the failing unit and config tests** in `test_units.py`.
  - `test_body_unit_renders`: render `iro-body.service` the way the installer does, for all four combinations of `IRO_MICS` and `IRO_AGENT`. With `exec_start`:
    - `backend.pi_dir` is the given PI_DIR;
    - `decider.edgewatch_dir` is there;
    - `speech.enabled=true` appears only with `IRO_MICS=1`;
    - `--no-agent` follows `body` only without `IRO_AGENT=1`;
    - `body` appears exactly once.
  - `test_iro_toml_safe_defaults`: loading `configs/iro.toml` gives:
    - `speech.enabled is False`;
    - `sound_direction.enabled is False`;
    - `arbiter.allow_agent_drive is False`;
    - `control.host == "127.0.0.1"`;
    - `backend.pi_dir == "~/pi_prithiveen"`.
- [ ] **Step 3: run them** to see them fail (`.venv/Scripts/python -m pytest tests/test_install.py tests/test_units.py` from `iro-autonomy/`).
- [ ] **Step 4: implement it.**
  - The new defaults and functions.
  - The guard, which runs before `say "1/7"`, for `PI_DIR`, `ROBOT_VENV` and `EDGEWATCH`.
  - Step 2 creates the robot venv if it's missing, with `make_venv "$ROBOT_VENV" --system-site-packages`.
    - It installs `~/robot-venv`'s own packages: `"$HOME/robot-venv/bin/python" -m pip freeze --local --exclude-editable` into a temp file, then `"$ROBOT_VENV/bin/pip" install -r` it. It does this only when `~/robot-venv` exists, and never writes there.
    - Then `pip install -e "$IRO_HOME"`.
  - Step 3 creates edgewatch's venv with `make_venv "$EDGEWATCH/.venv"`, without system packages (ruling 13 of 2026-11-27), and with no `sudo`.
    - `laya_check` replaces the automatic `laya install`, which runs only with `IRO_LAYA_INSTALL=1`.
    - Otherwise it warns that the decider stays off until the files are copied (`handoff/iro-bringup-runbook.md`).
  - Steps 5 and 6 (ZeroClaw and Ollama) run only with `IRO_AGENT=1`; otherwise each prints one line saying it was skipped.
  - Step 7 renders `@PI_DIR@`, `@IRO_SET@` and `@BODY_FLAGS@`, and installs `iro-agent.service` only with `IRO_AGENT=1`.
  - **The closing text lists:**
    - the start and stop commands, for perception and body only, plus the agent with `IRO_AGENT=1`;
    - the dashboard over SSH, `ssh -N -L 8765:127.0.0.1:8765 iro`;
    - `python -m iro acceptance --seconds 120`;
    - an uninstall list: stop the units, remove `~/.config/systemd/user/iro-*.service`, `systemctl --user daemon-reload`, `rm -rf ~/.config/iro ~/.local/share/iro`, then the two venvs and the checkout under `PI_DIR`.
  - **The header comment** shows the new defaults, and that `sudo` is never run.
- [ ] **Step 5: run iro-autonomy's whole suite.**
  - Expected: all pass, 126 plus the new tests.
  - Fix any test or doc that relied on the old `iro.toml` defaults (Review Focus 5), and say which in the report.
- [ ] **Step 6: update `iro-autonomy/README.md`'s install section:**
  - the defaults;
  - the opt-ins;
  - no `sudo`;
  - the protected folders;
  - Laya copied from the laptop;
  - the uninstall list.
- [ ] **Step 7: commit.** Message: "install_pi.sh follows the IRO rules: its own venv in ~/pi_prithiveen, no sudo, mics and agent off unless asked".

### Task 3: `frame_wall` in edgewatch's `/state` (spec D18)

**Files:**
- Modify: `src/edgewatch/emotion/pipeline.py`
- Test: `tests/test_emotion.py` (it already tests `state()`), or `tests/test_emotion_person.py` if its fakes fit better

**Interfaces:**
- Produces: `state()["frame_wall"]`, a float of wall-clock seconds rounded to 3 places, or `None` before the first frame. It is the `wall` of the frame `run()` last passed to `step()`.

- [ ] **Step 1: write the failing test,** `test_state_frame_wall`.
  - Drive the pipeline's `run()` with a fake camera whose frames carry `wall` values `1000.0`, `1000.1` and `1000.2`. Use the same fakes as the existing pipeline tests.
  - Assert `state()["frame_wall"] == 1000.2` after the run.
  - Assert a fresh pipeline's `state()["frame_wall"] is None`.
- [ ] **Step 2: run it** to see it fail.
- [ ] **Step 3: implement it.** Store `frame.wall` in `run()` before `step()`; don't change `step()`'s signature. Publish it in `state()`.
- [ ] **Step 4: run edgewatch's whole suite.** Expected: 317 passed, 3 skipped.
- [ ] **Step 5: commit.** Message: "edgewatch /state: frame_wall, the capture time of the current frame".

### Task 4: `python -m iro acceptance` (spec D16, D17)

**Files:**
- Create: `iro-autonomy/src/iro/acceptance.py`
- Modify: `iro-autonomy/src/iro/__main__.py` (the subcommand), `iro-autonomy/README.md` (a short section)
- Test: `iro-autonomy/tests/test_acceptance.py`

**Interfaces:**
- Consumes:
  - the config (`perception.url`);
  - edgewatch's `/state` keys: `now_wall`, `frame_wall` (Task 3), `frames`, `dropped`, `capped`, `fps`, `person.age_s`, `person.calls`, `person.error` and `settings.camera_fps`.
- Produces:
  - **The command:** `python -m iro acceptance [--seconds 120] [--warmup 20] [--max-temp 85] [--poll-hz 2] [--units iro-perception iro-body] [--no-start] [--out DIR]`.
  - **The functions:**
    - `run(cfg, args, io) -> int`;
    - `evaluate(samples: list[dict], sensors: list[dict], target_fps: float) -> dict`;
    - an `IO` object with `now()`, `sleep(s)`, `get_state() -> dict | None`, `read_sensors() -> dict`, `systemctl(*args) -> (rc, out)` and `proc(pid) -> dict | None`. The real one uses `urllib`, `/sys`, `vcgencmd` (if found), `/proc` and `systemctl --user`. Tests pass fakes.
  - **The report** goes to `--out`, which defaults to `runs/<UTC yyyymmdd-HHMMSS>-acceptance` under the working directory. It holds:
    - `report.json`;
    - `README.md`, in plain text, with the conditions first;
    - `samples.jsonl`;
    - `sensors.jsonl`.

- [ ] **Step 1: write the failing tests:**
  - `test_evaluate_pass`. Use samples at 2 Hz over 120 s with:
    - `frames` rising 15 per second;
    - `now_wall - frame_wall` of 0.08 s;
    - `person.age_s` up to 0.6;
    - `dropped` constant.

    Assert:
    - the result has `fps` ≈ 15.0;
    - `frame_age_p95` ≈ 0.08;
    - `person_age_max` 0.6;
    - `dropped` 0;
    - all criteria pass.
  - `test_evaluate_fails_each_criterion`: one case each for:
    - fps 12 (fails 15 ± 10%);
    - frame-age p95 0.25 s;
    - person age 1.4 s;
    - 3 dropped frames.
  - `test_guard_stops_units`: the fake sensors pass 85.0 °C at t = 30 s. Assert:
    - `systemctl("stop", ...)` was called for every started unit;
    - the run ended early;
    - `report.json` says `"stopped": "temperature"`;
    - the return code is 2.
  - `test_units_stopped_on_error`: `get_state` raises on the 5th poll. The units are still stopped, and the return code is non-zero.
  - `test_no_start_leaves_units`: with `--no-start`, the units are never started or stopped, unless the guard fires.
  - `test_warmup_not_scored`: frames dropped during the warm-up don't count.
- [ ] **Step 2: run them** to see them fail.
- [ ] **Step 3: implement it.**
  - **Starting:** `systemctl --user start`, one unit at a time in the given order. Then wait up to 90 s for `/state`.
  - **Scoring:** keep only samples after the warm-up.
  - **The metrics:**
    - fps is Δframes over Δwall;
    - frame age is p50, p95 and max;
    - person age is max and p95;
    - Δdropped, Δcapped and Δperson calls, plus person errors;
    - each unit's peak `VmHWM` in MB and its mean CPU share of a core;
    - temperature max and mean, clock min and mean;
    - the union of the throttle flags, in hex.
  - **The criteria:**
    - fps within ±10% of `settings.camera_fps`, defaulting to 15;
    - frame-age p95 under 0.2 s;
    - person age at most 1.0 s;
    - Δdropped equal to 0.
  - **The guard,** checked every second: at `--max-temp` or above, stop the units and record it.
  - **On every exit:** a `try`/`finally` stops the units it started, and a partial report is always written.
  - **Return codes:** 0 when all criteria pass, 1 when one fails, 2 when the guard stopped the run, 3 on an error.
- [ ] **Step 4: run iro-autonomy's whole suite.** All pass.
- [ ] **Step 5: add a short README section** (what it measures, the criteria, the guard, the defaults), then commit. Message: "iro acceptance: short timed runs with a temperature guard, measured from /state and /proc".

### Task 5: `iro_send.py`, resumable sha256-checked copies to IRO (spec D5)

**Files:**
- Create: `iro-autonomy/scripts/iro_send.py`. It runs on the laptop, from Python 3.11+, standard library only.
- Test: `iro-autonomy/tests/test_iro_send.py`

**Interfaces:**
- **The command:** `python iro-autonomy/scripts/iro_send.py [--host iro] [--retries 40] [--wait 5] LOCAL REMOTE` and `python iro-autonomy/scripts/iro_send.py [--host iro] --models EDGEWATCH_ROOT REMOTE_ROOT`.
  - `--models` sends the IRO model list from `EDGEWATCH_ROOT` to the same relative paths under `REMOTE_ROOT`. The list is a constant, `IRO_MODELS`:
    - `models/emotion/face_detection_yunet_2023mar.onnx`;
    - `models/emotion/ferplus_pd.onnx`;
    - `models/emotion/facial_expression_model_weights.onnx`;
    - `models/yolo/yolov8n_320.onnx`;
    - in `models/laya/en/`: `model_int8.onnx`, `tokenizer.json`, `tokenizer_config.json` and `rl_agent_config.json`.
- **The function:** `send(local: Path, remote: str, run, retries=40, wait=5.0, sleep=time.sleep) -> str`. `run(argv, input=None) -> (rc, stdout)` runs a command, and the tests fake it.
- **The algorithm:**
  1. Run `ssh HOST mkdir -p <dir>`.
  2. Hash the local file.
  3. If `REMOTE` already exists with the same sha256, return `"same"`.
  4. Read the size of `REMOTE.part` with `ssh HOST stat -c %s` (absent counts as -1).
     - If it is larger than the local file, delete it and start again.
     - If it is absent, run `sftp -b - HOST` with batch `put "LOCAL" "REMOTE.part"`; otherwise use `reput`.
     - Repeat until the remote size equals the local size, waiting `wait` seconds between tries, for at most `retries` tries.
  5. Run `ssh HOST sha256sum REMOTE.part`. On a match, run `ssh HOST mv -f REMOTE.part REMOTE` and return `"sent"`. On a mismatch, delete the `.part` and raise.
- **Paths:**
  - local paths in the batch are written with forward slashes and double quotes;
  - a leading `~/` on a remote path is stripped, so the path is relative and resolves in the home folder, where both
    sftp and ssh start;
  - remote paths are then quoted for the remote shell with `shlex.quote`. Quoting a `~` would stop the shell expanding
    it, which is why the stripping comes first.
  - add `test_remote_tilde_becomes_relative`: `~/pi_prithiveen/x` is passed to ssh and sftp as `pi_prithiveen/x`.

- [ ] **Step 1: write the failing tests** with a fake `run` that simulates a remote file system:
  - `test_send_fresh`;
  - `test_send_resumes_after_drop`: the first `put` leaves 40% and returns rc 255, then `reput` completes;
  - `test_send_restarts_when_part_too_big`;
  - `test_send_sha_mismatch_raises_and_removes_part`;
  - `test_send_same_skips`;
  - `test_batch_quotes_windows_path`: `C:\Users\a b\x.onnx` becomes `put "C:/Users/a b/x.onnx" ...`;
  - `test_models_list_matches_profiles`: every `IRO_MODELS` path exists in the repo's `models/`, given the LFS checkout. It skips when the files are pointers.
- [ ] **Step 2: run them** to see them fail.
- [ ] **Step 3: implement it.** The real `run` uses `subprocess.run([...], input=..., capture_output=True, text=True)`.
- [ ] **Step 4: run iro-autonomy's whole suite.** All pass.
- [ ] **Step 5: commit.** Message: "iro_send.py: resumable, sha256-checked copies from the laptop to IRO".

### Task 6 (controller): the runbook and the handoff docs

**Files:**
- Create: `handoff/iro-bringup-runbook.md` (tomorrow's exact commands, with the one stop) and `handoff/iro-bringup-rulings.md` (the decisions log)
- Modify:
  - `handoff/README.md` ("Where things stand", next steps);
  - `CLAUDE.md` (the IRO rules line: git on IRO allowed);
  - `prompt.txt` (the state and the rules).

- [ ] Write them, then run the final whole-branch review over Tasks 1-6.
- [ ] Run `/codex:review` in parallel.
- [ ] Fix what they find in one wave, then push `iro-companion`.
