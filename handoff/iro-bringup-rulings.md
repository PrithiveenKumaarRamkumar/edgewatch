# Rulings and open minors: IRO's bring-up (from 2026-11-29)

This log records the decisions Claude took while building the bring-up and while running it on IRO. The upfront
decisions, D1-D21, are in `docs/superpowers/specs/2026-11-29-iro-bringup-design.md`. The plan is
`docs/superpowers/plans/2026-11-29-iro-bringup.md`, and the user's words are in
`handoff/requests/2026-11-29-iro-bringup.md`.

The user asked for no approval stops ("Go as per recommendation and don't make any interrupt stops in between for
my approval"), so every choice is made by recommendation and recorded here. The user can overturn any of them.

Format: `Ruling: what was decided — why — cost if wrong`.

## How it was built (laptop, 2026-11-29)

- **Process:** subagent-driven development, with a fresh implementer and a task review for each task. Each review's
  findings went through fix rounds, each followed by a scoped re-review. A final whole-branch review came last, and one
  fix wave took all of its findings (rulings 17 and 18).
- **Models:**
  - until the user's instruction, implementers ran on Sonnet, and reviewers on Sonnet or Opus (the installer and the
    acceptance tool were reviewed on Opus);
  - after it, every agent runs on Opus 5.5 ("Strictly use Opus5.5 for all agents").
- **Commits on `iro-companion`:**

  | Commit(s) | What |
  |---|---|
  | `16148e0` | the design and the plan |
  | `472ddf3`..`bb6e1d5` | Task 1: the `~/pi` backup |
  | `f99e2f8`, `58cfae3` | Task 2: the installer |
  | `082b991`, `6826a49` | Task 3: `frame_wall` |
  | `6bf110d`, `e4fb915`, `ff913b5`, `511805d` | Task 4: `iro acceptance`, plus edgewatch's `late` |
  | `4f3d176`, `1f4822b`, `bf47c1b` | Task 5: `iro_send.py` |
  | `1002320` | Task 6: the runbook, this log and the handoff |
  | `256626a`, and the docs commit after it | the final review's fix wave: the code and tests, then the docs and the runbook |

## Rulings, in order

1. **Ruling:** commit at the end of each task, and push after the final review. **Why:** spec D21; the user's
   standing rule to keep the companion work up to date on the remote; this laptop's temporary profile. **Cost if
   wrong:** commits the user would have batched differently.
2. **Ruling:** work in place on `iro-companion`, with no worktree. **Why:** `models/` is a 3.26 GB Git LFS checkout,
   and long paths are off. **Cost if wrong:** none.
3. **Ruling** (Task 1): the review package for `iro-robot/pi/` proves the copy by tree hash and exec-bit count, with
   no 228-file diff. **Why:** the copy is a `git read-tree` of `pi_prithiveen/`, so equal tree hashes mean equal
   files. **Cost if wrong:** none.
4. **Ruling** (Task 1): the `pi/` row in `iro-robot/README.md` states the IRO sha256 check as a rule still to be
   carried out ("not done yet"), not as a record. **Why:** the plan's wording read as if the check had happened.
   **Cost if wrong:** none.
5. **Ruling** (Task 2): the review's minor findings were fixed in the same round as the Important ones. **Why:** they
   are in the same lines, cheap, and robot-facing, and the installer runs on IRO tomorrow. **Cost if wrong:** a
   larger fix diff.
6. **Ruling** (Task 2): the code defaults changed with `iro.toml`:
   - `config.py`'s `DEFAULTS` and `backend/pi.py`'s fallback now say `~/pi_prithiveen`, `~/pi_prithiveen/edgewatch`
     and `speech.enabled = False`.

   **Why:** spec D9 (the mics open only when someone asks) and D11 (a hand-run command on IRO never imports `~/pi`).
   **Cost if wrong:** none. The laptop passes `--set` and uses the sim backend.
7. **Ruling** (Task 2, for the runbook): `iro-body.service` has `Wants=iro-perception.service`, so starting the body
   starts the camera too. The one stop therefore comes before any start of either unit, and before any
   `iro acceptance` run. **Cost if wrong:** none.
8. **Ruling** (Task 3): `frame_wall` is set after `step()` returns, against the plan's "before `step()`". **Why:** D16's
   criterion is the staleness of the results `/state` describes, and the plan's wording was Claude's error. **Cost
   if wrong:** the metric includes one processing step, which is what an acceptance run should see.
9. **Ruling** (Task 4): a backstop. A transient `systemd-run --user --on-active=…` timer stops the units even if the
   tool dies (SIGKILL, out of memory). It is cancelled only when every stop is confirmed. **Why:** IRO has no cooler
   and no tmux, and the guard is the only thing watching the temperature. **Cost if wrong:** one transient user unit
   per run, gone when it fires or is cancelled.
10. **Ruling** (Task 4): edgewatch's `/state` gains `late`, a live frame that arrives more than 1.5 camera periods
    after the previous one.
    - It covers the camera or the processing being slow. It is `None` without `camera.fps`, and not counted for video
      files.
    - Acceptance scores "no frames lost" with Δ`dropped` for files and Δ`late` for live sources, and says which.

    **Why:** edgewatch's `dropped` counts only video-file replay, so D16's criterion couldn't fail on IRO's live
    camera. **Cost if wrong:** one counter in `/state`.
11. **Ruling** (Task 4): the review's minor findings were fixed across two rounds, together with the Critical and
    Important ones. Among them:
    - signals turn into clean stops;
    - the guard fails closed: no start when the temperature is unreadable or already at the limit, and three
      unreadable readings in a row count as a guard stop;
    - every stop is confirmed;
    - cgroup totals count Laya's child process;
    - the headline follows the return code, so a run the guard cut short never reads as PASS;
    - the report carries fuller conditions;
    - a refusal for heat stops nothing.

    **Why:** the tool controls units on a hot robot tomorrow. **Cost if wrong:** larger fix diffs.
12. **Ruling** (Task 4): kept as it is, a failed `is-active` in the preflight counts a running unit as stopped, so that
    unit is stopped at the end. **Why:** it errs on the safe side, and the README says so. **Cost if wrong:** a unit the
    user started gets stopped.
13. **Ruling** (Task 5): `models/emotion/retinaface_mv1_0.25.onnx` (1.7 MB) joins `IRO_MODELS`, which extends D4's list.
    **Why:** it is the agreed fallback detector (`docs/VISION_BENCH.md`, 1a). `configs/iro_deepface.yaml` tells the user
    to copy it, and switching without it stops `iro-perception`. It stays out of the installer's required checks.
    **Cost if wrong:** 1.7 MB more over the hotspot.
14. **Ruling** (Task 5): the review's minor findings were fixed in the same round. Among them:
    - errors carry the reason;
    - a lasting fault stops early;
    - ssh calls can't hang;
    - the rename is safer (`mv -fT`, a sha check before raising);
    - `sync` runs before the rename;
    - each file prints its progress.

    A second round (`bf47c1b`), after the re-review on Opus:
    - a stalled ssh call is retried like a dropped one, within the same bounded tries;
    - `SSH_TIMEOUT` is 120 s, above ssh's own 95 s limit;
    - an scp-style remote path (`iro:~/...`) is refused.

    **Why:** the helper runs over a flaky link tomorrow. A single hotspot stall would otherwise have ended the 0.8 GB
    copy, and an scp-style path made junk folders on IRO. **Cost if wrong:** a larger fix diff.
15. **Ruling** (the user's instruction, 2026-11-29): from then on, every agent runs on Opus 5.5.
    - The Sonnet reviewer running on Task 5 was stopped, and its review rerun on Opus.
    - Fix rounds now go to a fresh Opus implementer that carries the brief, the report file and the findings, instead
      of resuming a Sonnet one.
    - The work built or reviewed earlier on Sonnet or Haiku gets Opus coverage from the final whole-branch review.

    **Cost if wrong:** none.
16. **Ruling:** Codex's adversarial review can't be started by Claude (the command is for the user to type), so the
    user was given the exact `/codex:adversarial-review --background --base ebaef18 …` line. Its findings are folded
    in, with rulings, when they arrive. **Cost if wrong:** none.
17. **Ruling** (the final review, Opus, 2026-11-30): one fix wave takes every finding:
    - **C1:** after step 5 every push to IRO was refused. The models are Git LFS pointers, and git 2.36 and later
      clear the skip-worktree mark of a left-out file once it is on disk;
    - **I1:** "a dropped session sends SIGHUP" was false without `-t`, and steps 6, 10 and 11 ran in the foreground.
      Also two code guards: one run at a time, and a dead run's backstop done before the start;
    - **I2:** `iro-robot/README.md`'s tar and rsync recipes would pull in, or delete, `~/pi_prithiveen/edgewatch`,
      `.venv` and `runs`;
    - **Minors 1-12**, including the two deferred minors the review's triage picked: `backend/pi.py`'s text, and
      clearing a concurrent run's backstop.

    **Why:** each is cheap, and all bear on the run on IRO. **Cost if wrong:** one larger re-review.
18. **Ruling** (the fix wave): the choices made while fixing.
    - **C1:** `git config sparse.expectFilesOutsideOfPatterns true`, right after `git sparse-checkout set`. A scratch
      repo checked it with the exact step-4 commands, without and with git-lfs on the IRO side. That check also found
      a worse case: with git-lfs and without the setting, the push goes through and deletes the real models. So step
      5's check also looks for the `S` mark on every model, since `git status` alone is clean in that case.
    - **I1, the docs:** the drop check is `pgrep -af '[i]ro acceptance'`. A plain `'iro acceptance'` matches the shell
      that runs a compound remote command, so it would never print nothing. Step 2's `pgrep` got the same brackets,
      for the same reason.
    - **I1, the code:** the other-run check reads each process's arguments in `/proc`. A `bash -c` wrapper holds the
      command as one argument, so it never counts. When `/proc` can't be read, the tool refuses (fail closed). A
      leftover timer's units come from its service's `ExecStart`, else its description, which each new backstop now
      sets. A timer that fired already is only cleared. When a timer's units can't be read, or a stop can't be
      confirmed, the timer stays armed and nothing starts.
    - **Minor 1:** doctor's advice for a missing Laya follows the backend: on `pi` (IRO), copy the files from the
      laptop; on `sim` (a laptop), `laya install`.
    - **Minor 6:** the report carries `frame_age_means` in `report.json` and in `README.md`.
    - **Minor 9:** `iro_send.py` refuses a Git LFS pointer in single-file mode too, and `--models` checks every file
      before it sends any.

    **Why:** each choice keeps a refusal or a stop on the safe side, or makes a check that can actually pass. **Cost if
    wrong:** a run refused that could have gone ahead; the message says why.
19. **Ruling** (after the fix wave's re-review, on Opus): every finding was addressed, with no new Critical or Important
    issue, but five new Minors came up.
    - **Two of the Minors matter for tomorrow, so Claude fixed them in its own runbook:**
      - "never run `git checkout` in the checkout" now applies only once step 5 has copied the models in, since step 4
        does its own first checkout;
      - the drop check accepts `failed` as well as `inactive`, because a unit that misses its stop timeout reads
        `failed`, and the tool counts that as stopped too.
    - **Two stale lines were fixed in the same pass:**
      - "One stop, before step 9" now says "at step 9";
      - next step B in `handoff/README.md` is marked done.
    - **The other three were parked**, and are listed below.

    **Why:** tomorrow the runbook is carried out as written. **Cost if wrong:** none.

## Minors still open

Each was reviewed and judged not to block the work. The final whole-branch review triaged them again, and its fix
wave closed three: `backend/pi.py`'s error text, clearing a concurrent run's backstop, and a leftover whose stop
failed being reported as "stopped" (each leftover's record now says what was done).

- **`iro-robot/README.md`:** one line over the wrap width; the "short demo runs until the cooler" constraint isn't in
  its rules list (it is in the design and the runbook).
- **The installer:**
  - `$WORKSPACE` is guarded but not normalised (it only matters with `IRO_AGENT=1`);
  - `C:/` counts as absolute on Linux too (contrived);
  - the static no-sudo test misses `echo "$(true; sudo id)"` (no such line exists);
  - its `trap … EXIT` would replace another EXIT trap (there is none).
- **edgewatch:**
  - `pipeline.py` keeps `t`, `source`, `finished` and `frames` on one long line;
  - `frame_wall` is set only in `run()`, by design.
- **`iro acceptance`:**
  - a warning added after `finish()` raised goes to the report, not stderr;
  - a few-bytecode signal window at the top of the `finally` (the backstop covers it).
- **`iro_send.py`** (Task 5's three deferred minors):
  - the docstring says "any ':' in the first folder", but absolute paths are exempt (harmless: scp's form never starts
    with `/`);
  - after a late `rm`, the `mv` failure message says the `.part` was kept, though it's gone (the run still stops
    safely);
  - a wrong file across two runs of the same file is possible in theory (the runbook can't reach it, and rc 255 retries
    already had it).
- **Left open by the fix wave:**
  - `iro acceptance` reads a leftover timer's state from `systemctl list-units --plain` columns, which only fakes have
    tested so far;
  - `iro-robot/README.md`'s tar recipe would still pull in an `edgewatch.bundle` that step 4 left behind after a
    failure (step 4 removes it when it succeeds);
  - the I2 recipes are untested here: this laptop has no rsync, and Git Bash's `tar` is blocked.
- **Parked after the fix wave's re-review** (ruling 19):
  - the runbook's "it runs on to its end" holds for `iro acceptance`, but a talkative command, such as step 6's
    installer, can die at its next write once sshd notices a drop. Step 6 has its own check and is safe to repeat;
  - D19's gate names only "fix `backend/pi.py`" as the remedy, but a FAIL in the decider section needs a different fix.
    Claude raises any step-7 FAIL at the step-9 stop;
  - when old backstop timers can't be settled, `iro acceptance`'s headline says both "could not be dealt with" and
    "was dealt with first". A test pins this wording;
  - `python -m iro --help` still says "doctor check ~/pi";
  - the tar recipe would also pull in an `edgewatch.bundle.part` left behind by an interrupted step 4.

Not review findings, but limits the Task 5 implementer noted: the protected-folder check compares names and doesn't
follow links on IRO; a REMOTE that is an existing folder is refused only at the rename; `sync -- FILE` is untested on
Linux (if it fails, the copy stops before the rename and keeps the `.part`).

## On IRO (2026-11-30)

Filled in as the runbook (`handoff/iro-bringup-runbook.md`) runs. Times are IRO's clock.

- **Step 0:** the user pasted the key line through Raspberry Pi Connect, while tethered to IRO.
- **Step 1:**
  - IRO's host key matched `SHA256:ieA0kFTCUndVWpd7vtVVvtBsGz1b/xvBs/nSaVTQwNc`, and `ssh iro` logged in as `irorobo`
    with this laptop's key, at 15:15, 8 minutes after boot.
  - OpenSSH then added IRO's RSA and ECDSA host keys under `iro-pi` by itself, over the connection already verified
    with the ED25519 key.
- **Step 2, the survey,** cleared every stop condition:
  - no `~/pi` program running, and ports 8080, 8765, 8770 and 8771 free;
  - no `iro-*` units, and none of the folders the installer creates;
  - 44.4 °C idle, `throttled=0x0`, ARM 1.6 GHz;
  - the supply read 5.03 V (`EXT5V_V`), the phone charger;
  - 3.5 GB of RAM available, and 19 GB of disk free;
  - `v4l2-ctl` present;
  - the camera is an Arducam OV9782 USB Camera (UC852) at `/dev/video0`;
  - Python 3.13.5 and git 2.47.3.
  - `~/robot-venv`'s own packages: cffi 2.1.1, pycparser 3.12, srt 3.5.3, vosk 0.3.45 and websockets 17.4.
- **Step 3, the backup:** IRO's live `~/pi` matched `iro-robot/pi/` exactly, 228 files each side, all
  sha256-identical. So the backup is verified before any change on IRO.
- **Step 4, git:**
  - the 48.4 MB bundle was sent and sha256-checked;
  - the sparse clone is `~/pi_prithiveen/edgewatch` at `3ee6b99` (223 MB, no `models/`), with a clean status;
  - IRO has no git-lfs;
  - the laptop has the push remote `iro`.

- **Step 5, the models:**
  - all 9 were sent and sha256-checked: about 805 MB in 9 min 4 s, roughly 1.5 MB/s over the hotspot;
  - `git status` stayed clean, and every model kept its `S` mark on IRO's git 2.47.3;
  - a test push (`2b4a37b`) updated the checkout in place, and Laya's sha256 still matched.
- **Step 6, the installer:**
  - rc 0, in 23.5 min (20:29-20:52 UTC). pip retried several hotspot drops itself (piwheels timeouts, SSL EOF);
  - the wheels on IRO are numpy 2.5.4, onnxruntime 1.31.1, OpenCV 5.0.0 (the 5.0.0.93 wheel) and tokenizers 0.23.3;
  - `emotion verify` passed (YuNet, FER-Plus), and Laya's files were good;
  - `iro.env` names the Arducam's by-id path and `configs/iro_fer.yaml`;
  - the two units are disabled at boot and inactive;
  - the agent and Ollama were skipped.
- **Step 7, `iro doctor`:**
  - every driver in `~/pi_prithiveen` was found;
  - Laya int8 took 900-902 ms per decision on 2 threads;
  - one FAIL, expected: edgewatch wasn't running;
  - the warnings were expected, plus `mic.listener` failing to import `emotion_bank` (see below);
  - 63.7 °C after the Laya timing.
- **Step 8, step C, the camera** (Arducam OV9782, uvcvideo):
  - MJPG offers 1280x800, 1280x720 and 800x600 at 15-120 fps, and 640x480 and 320x240 at 30-120 fps only;
  - YUYV offers only 1280x800 and 1280x720, at 10 fps;
  - asked for 640x480 with no format, OpenCV got 1280x720 YUYV at 10 fps (10.8 delivered);
  - asked for MJPG first, it got 640x480 MJPG with the driver at 30 fps (31.8-32.0 delivered);
  - IRO read 53-54 °C.
- **Read in full on the user's prompt:** `teleop.py` and `companion.py`. They agree with iro on how the parts and the
  Director are built, on the head going to `REST_HEIGHT` 90 %, on the held scenes, the levels, and `director.stop()`
  stopping the motors. Four differences were left for later:
  - `companion.py` puts `mic/` on `sys.path`, and iro doesn't, so `mic.listener` can't import. It only matters once
    the mics are on, which needs the user's OK;
  - teleop starts in the held `idle` scene, and iro doesn't;
  - iro's shutdown skips `player.close()`;
  - iro's head trim is 120 ms at `head_speed`, against teleop's 60 ms at the Director's turn speed.

20. **Ruling** (step 1): the runbook's `sed` turned `ssh-keyscan`'s comment line (`# iro.local:22 SSH-2.0-…`) into a
    malformed `known_hosts` line. Claude removed that line. The runbook now filters comments out (`grep -v '^#'`)
    before the `sed`. **Why:** a clean `known_hosts`, so ssh never warns. **Cost if wrong:** none.
21. **Ruling** (step 7, D19's gate): `~/pi`'s `Director.set_head_power(delta)` takes a change, but iro sent an absolute
    percent, so one press of `m` would have taken the head to 180 %. `pi.py` now sends the difference from
    `head_power`, with a test that models the real Director. **Why:** D19 says to fix `pi.py` first. **Cost if
    wrong:** none; only teleop's n and m keys reach it.
22. **Ruling (D22, step C's answer):** `camera.fourcc: MJPG` in the IRO profiles. With it, OpenCV sets the format
    before the size, for live cameras only. The options:
    - **a. MJPG at 640x480, 30 fps, capped to 15 (recommended).** It is the size every benchmark number was measured at.
    - **b. YUYV at 1280x720.** Only 10 fps, on frames twice the size.
    - **c. 800x600 MJPG at its native 15 fps.** Not the measured size.
    - **d. 320x240.** Too small for faces at a distance.

    **Cost if wrong:** MJPG adds a JPEG decode step, and in low light the exposure is limited to about 33 ms.
23. **Ruling (D23, the user's note):** the camera sits on the head, which rests tucked inside the shell and sees only
    the shell. So before the demo the head is lifted to 90 %, the `REST_HEIGHT` that `teleop.py`'s Director uses,
    with `~/pi_prithiveen`'s own head driver. It is tucked back in at the end. Step D's `iro-body` keeps it at 90 %
    between scenes, and when it starts, its Director re-homes the head (down, then up) within the 20 s warm-up. The
    options were (a) this, (b) running the demo with `iro-body`, which would make it step D, or (c) a lift option in
    `iro acceptance`, which is more code than one command. **Cost if wrong:** a few seconds of head motion.
24. **Ruling** (after an Opus review of fixes 21-22): the camera reads back the mode it really got. That is its
    backend, format, size and driver fps. OpenCV's V4L2 backend falls back without an error, as a refused MJPG became
    1280x720 YUYV here. So the mode is printed once to the journal, with a WARNING when it differs from what was asked.
    `/state` publishes `camera_mode` and `frame_size` [w, h], and iro's tracking already prefers that real size.
    The acceptance report records both. The same review also brought:
    - **The profile probe:** edgewatch's own `open_camera` with the IRO profile, run on IRO, gave V4L2 MJPG 640x480
      at 15.03 fps after the cap. None of its frame gaps was over 100 ms, so "no frames lost" can pass on this camera.
      The 13.9 fps of a first probe was the stream starting up.
    - **Head power:** `pi.py` now refuses a Director without `head_power` (a `BackendError`) instead of guessing. It
      returns the power the Director now has, which body's reply reports. The test fake now behaves like the real
      Director.
    - **Left for later:**
      - a JPEG that fails to decode ends the live source, and systemd restarts perception (rare at this data rate);
      - teleop's power counter restarts at 100 while the Director's value lives on;
      - at 640x480 the camera's slowest MJPG rate is 30 fps, which halves the exposure time in low light (note the
        room's light in `--note`).

    **Why:** the reports must name the camera mode actually used. **Cost if wrong:** one line in the journal per start.

**Steps 9-12 on IRO (2026-11-30):**
- **Step 7, again,** after the `pi.py` changes: the same result. Laya took 892-896 ms per decision, and the only FAIL
  was edgewatch not running. The camera's read-back was V4L2 MJPG 640x480 at a driver 30 fps, with no mismatch.
- **Step 9, the stop:** Claude told the user what would run, and stopped. The user answered "6.a" (the question
  rendered as the list's sixth item): all of it. They added that the room is "a lab space with well lit lamps".
- **Step 10:**
  - the head lift was acknowledged (`OK LIFT:POS:90`);
  - the demo PASSED, at 15.00 fps, frame-age p95 0.080 s and a peak of 72.7 °C;
  - the dashboard was opened in the laptop's browser through the tunnel;
  - the backstop timer was seen armed during the run, and gone after it.
- **The cool-down** wasn't needed: IRO read 65.3 °C after the demo.
- **Step 11, step D,** PASSED: 15.00 fps, frame-age p95 0.101 s and a peak of 80.4 °C, which reached the soft
  temperature limit (`0x80000`). Laya made 9 decisions, and the reflex table chose most of the scenes.
- **Step 12:**
  - the head was tucked back in (`OK LIFT:HOME`) and the tunnel closed;
  - the reports and logs were copied to `handoff/bench/iro-bringup-2026-11-30/`, where the write-up is;
  - both units are inactive, and no timers are left.

25. **Ruling** (step 10): once, the laptop couldn't resolve `iro.local`, because the hotspot drops mDNS from time to
    time. `~/.ssh/config`'s `HostName` was set to IRO's address, 10.129.155.80, for the session. That is the
    runbook's own fallback, and `HostKeyAlias iro-pi` still checks IRO's key. **Why:** the tunnel and the runs mustn't
    fail on a name lookup. **Cost if wrong:** after a DHCP change, `HostName` goes back to `iro.local`.
26. **Ruling** (steps 10 and 12): the head lift and the tuck each ran in a short program that kept the board's link
    open 15 s after the command, with `Head(verbose=True)` so the board's acknowledgement printed. **Why:** the lift
    command returns at once, but the actuator is slow, and `esp_link` resets the boards when it opens their ports.
    **Cost if wrong:** 15 s per move.

**The second runs (2026-11-30, the user's request):** the demo PASSED (15.00 fps, p95 0.081 s, 74.3 °C), and so did step
D (15.00 fps, p95 0.087 s, 83.2 °C, Laya played `comfort` for an angry face). The head was lifted before them and tucked
in after them. Both units are inactive, and no timers are left. See `bench/iro-bringup-2026-11-30/README.md`.

27. **Ruling:** stopping the first run's background tunnel task ended its shell but left `ssh` itself running (pid
    16888), still forwarding port 8765. The second run's new tunnel therefore couldn't bind, and the demo used the old
    one instead. After the runs, Claude stopped that `ssh` process by its pid, since Claude had started it, and
    checked that port 8765 was free. **Why:** a tunnel left over can't harm IRO, but it holds the port and a
    connection open. **Cost if wrong:** none. Next time, stop a tunnel by its `ssh` process, not by its task.

**Session end (2026-11-30, 17:19 IRO time):** the user unplugged from IRO. IRO was left quiet:
- both units inactive and disabled;
- no timers and no iro or edgewatch process;
- the serial ports and the camera free;
- the head tucked in;
- the checkout clean, at 60.4 °C.

The laptop's `~/.ssh/config` went back to `HostName iro.local`, the runbook's default. The IP fallback is in step 0.

**After the unplug:** IRO's checkout stayed at `02c54fe`, because it was unplugged before the last push could reach
it. GitHub has the newer, docs-only handoff commits, and the code on IRO is current. The next session brings it up to
date with its first `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`.

**Codex's adversarial review (2026-11-30, after the runs):** needs-attention, with 6 findings (5 high, 1 medium),
recorded verbatim in `handoff/codex-review.md`, "Third laptop (2026-11-30)". They are open: the next session
verifies each one against the code and rules on it here before IRO is touched again.

