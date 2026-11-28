# Rulings and open minors: iro-companion's first work (2026-11-27)

This work built `docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md`, which implements the approved
design `docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md`.

- **How it was built:** subagent-driven development. Each task had a fresh implementer and a fresh task reviewer.
  Then came a final whole-branch review on Opus, `/codex:review`, one fix wave of 22 items, and a scoped re-review.
- **The ledger** lived in the git-ignored `.superpowers/sdd/` and was deleted after this handoff. Everything in it
  that matters is here.
- **The commits** are all on `iro-companion`:
  - `91ef570` on `iro-vision-bench`: Task 1, merged as `0e59785`;
  - `3e92563`: the code, Tasks 2-8 plus the fix wave;
  - `45c5571`: the laptop measurements, Task 9;
  - this handoff: Task 11.

Format: `Ruling: what was decided — why — cost if wrong`. The user can overturn any of them.

## Rulings, in order

1. **Ruling:** work in place on `iro-companion`, with no worktree. **Why:** the plan's Global Constraints say so; the venvs and `data/` are
   git-ignored, a new worktree would need its own 3.26 GB Git LFS checkout of `models/`, and long paths are off. **Cost if wrong:** none; the work can move.
2. **Ruling:** stage during the build and commit only when asked. Review packages compared `git write-tree`
   snapshots. **Why:** the user's commit rule and the plan outrank the skill's commit steps. **Cost if wrong:** none; the work was
   committed in two commits at the user's 3a.
3. **Ruling:** `.superpowers/` is excluded through `.git/info/exclude`, which is local only. **Why:** this checkout
   didn't ignore the workspace. **Cost if wrong:** none.
4. **Ruling:** in Task 1, the controller did the commit, push and merge after the task review. **Why:** these are
   side effects, approved by the user's 1a. **Cost if wrong:** none.
5. **Ruling:** plan Task 10 became the skill's final whole-branch review plus `/codex:review`, and Task 11 waited
   for the user's word. **Why:** that is the plan's own wording. **Cost if wrong:** the handoff comes later.
6. **Ruling:** models.
   - Implementers on Sonnet, except Haiku for Task 1, a one-function test edit.
   - Task reviewers on Sonnet, except Opus for Task 3 (threading) and Task 7 (the installer).
   - The final review on Opus.

   **Cost if wrong:** a pricier or slower seat.
7. **Ruling** (pre-flight, Task 7): `install_pi.sh`'s usage comment names both IRO profiles, so the test's literal
   check holds while the mapping itself lives in `effective_profile`. **Cost if wrong:** one comment line.
8. **Ruling** (Task 3): after a failed person-check call, `t` keeps the last successful check's time, and
   `count=None`, `persons=[]` and `error` mark the failure. **Why:** the design's "cleared result" means no stale
   persons, which holds. **Cost if wrong:** after a failure, `age_s` shows the last success's age.
9. **Ruling** (Task 3): `calls` and the result change together under one lock. **Why:** the tests read the result as
   soon as `calls` moves. **Cost if wrong:** none.
10. **Ruling** (Task 3, an Important finding that touched the brief's tests): each box coordinate is cast to a Python
    float before rounding. The fake detector returns float32 like the real one, and the tests check types and plain
    JSON. **Why:** the design requires clean JSON fractions in `/state`, and the amendment strengthens the brief's
    tests, never weakens them. **Cost if wrong:** two extra assertions.
11. **Ruling** (Task 6, before its review): stale branch mentions in the touched files say `iro-companion`.
    **Cost if wrong:** none.
12. **Ruling** (Task 6): a regression test for wrapped `ExecStart` lines, with `exec_start` taking a folder.
    **Why:** every fix gets a test. **Cost if wrong:** one small test.
13. **Ruling** (Task 7): new edgewatch venvs are made without `--system-site-packages`, so the pinned OpenCV is the
    only one a new venv sees. IRO's camera is USB, read through OpenCV. **Cost if wrong:** a robot with a Pi camera
    (Picamera2) would need the flag back.
14. **Decision** (Task 7, accepted at review; not labelled a ruling): `install_pi.sh:29` ends with
    `|| { echo "$EMOTION_CONFIG"; exit 1; }`, not the decision's literal `|| exit 1`, so the conflict message isn't
    swallowed. **Cost if wrong:** none.
15. **Ruling:** the final review of Tasks 1-8 ran while Task 9 waited for the user. **Why:** the review needs almost
    no local memory, and nothing builds on Task 9. **Cost if wrong:** Task 9 got a task review, not the
    whole-branch one.
16. **Ruling:** the final fix wave had one fixer and 22 items:
    - every Important finding, and the review's must-fix minors;
    - Codex's three non-Task-9 findings;
    - cheap robot-facing hardening: the worker's catch-all, the doctor's stale warning, the empty-model message,
      better installer stops, the execute bit on `install_pi.sh`, and the cheap tests the review named.

    Out of scope: `/state` reporting effective rather than configured settings, lint, `exec_start` whitespace, and
    the `_printed` reset. **Cost if wrong:** those stay open, as listed below.
17. **Ruling:** the fix wave and its re-review ran before Task 9. **Why:** so the measurements reflect the final
    code. **Cost if wrong:** none.
18. **Ruling** (the fix wave): an unreadable detector result turns the person check off. A raising `detect()` is
    still retried. **Why:** an unreadable result is a contract error, not a transient one. **Cost if wrong:** one
    malformed model output stops the check until the eyes restart.
19. **Ruling** (the fix wave): the installer tests put failing stand-ins for `sudo`, `apt`, `apt-get`, `python3`,
    `systemctl`, `ollama` and `zeroclaw` first on PATH, as a tripwire. **Cost if wrong:** none.
20. **Parked:** after a fatal person-check error, `state()` keeps the old `age_s` beside the error. **Ruling:**
    cosmetic; the error is what a reader acts on. **Cost if wrong:** a stale age shown next to an error.
21. **Parked:** a stale sentence at `iro-autonomy/CLAUDE.md:35-36`. **Ruling:** fixed with this handoff.
22. **Parked:** an exception whose `str()` itself raises would escape the worker's catch-all. **Ruling:** contrived;
    no path in this code produces one. **Cost if wrong:** the thread ends with a traceback.
23. **Ruling** (Task 9): the controller's suite runs on `3e92563` satisfied the task's first step. **Why:** re-running
    adds about 5 minutes and memory pressure for no new information. **Cost if wrong:** none; it was the same commit.
24. **Ruling** (Task 9, from Codex): the 30-fps eldercare clip is sampled at 15 fps, keeping every other frame and
    its 66 s duration, and every clip plays at its own rate. **Why:** that is what IRO's capped camera delivers; the
    plan's `camera.file_fps=15` played the clip in slow motion. **Cost if wrong:** none.
25. **Ruling** (Task 9, from Codex): the onnxruntime version is read through `edgewatch.winrt.import_onnxruntime()`.
    **Cost if wrong:** none.
26. **Ruling:** the SDD workspace was kept until this handoff was written, then deleted. **Cost if wrong:** none.

Two more decisions came before the build. The Codex sandbox, `[windows] sandbox = "unelevated"` in
`~/.codex/config.toml`, was turned on with the user's 7a. The design's open question was answered by the user (1a).

## Minors still open

Each was reviewed and judged not to block a merge.

- **Camera tests:**
  - No test covers a failed `retrieve()`, or `Frame.index` counting only delivered frames.
  - One test unpacks a `make` it doesn't use.
- **Person check:**
  - No test pins `t` after a failure, or that each error is printed once. `_printed` also resets after a success,
    so an intermittent error prints again each time it comes back: at most about twice a second.
  - Failed calls count toward `ms_p50` (`person.py:141-143`).
  - The person-check p50 differed between the two profiles on the same clip (72.0 against 51.8 ms), which points to
    run-to-run noise.
- **`/state` "settings"** reports configured values, not effective ones:
  - `score_threshold` is None when a profile relies on the detector's default;
  - `opencv_threads` can read "auto";
  - `enforce_fps` reads true for a video file or a Picamera2 source, which is never capped.

  This has no effect with the IRO profiles on IRO's USB camera.
- **`iro doctor`:**
  - On partial data it prints "None OpenCV threads", "None persons" or "last None s ago". It never raises.
  - Its tests don't cover "2 threads", "auto", "0 persons" or the not-capped case.
- **`exec_start`** in the unit test doesn't strip whitespace before `ExecStart=`. Both units start that line at
  column 0.
- **Test lint:** an f-string with no placeholders in `make_pipeline`. The plan mandated it.
- **`stream.max_side: 800`** in `iro_deepface.yaml` repeats the base value. The plan mandated it.
- **Task 9:**
  - The README's "The brief quoted …" wording, which should cite the source rows.
  - `laya-bench-report.md` contains an absolute local path.
  - The battery stop runs only at the script's start. Every row records its own power state.

## Fixed in the fix wave, for the record

The person worker's silent death, `run()` closing an enabled check, the stall test's first delivery, the delivered
fps under the cap (which `emotion record` relies on), installer test isolation, the conflict-path test, quotes in
`iro.env` kept exactly as systemd reads them, the doctor's stale-check warning, the old-edgewatch "no new lines" test, the empty-model message, the selected path
in the printed doctor command, better installer stops, the right branch name, the OpenCV comment, the execute bit on `install_pi.sh`, the
stale guidance in the README, `iro.toml` and `iro-autonomy/CLAUDE.md`, the MediaPipe reach in `EMOTION_FER.md`, the
RetinaFace fallback recipe, and the measured-reason comments.
