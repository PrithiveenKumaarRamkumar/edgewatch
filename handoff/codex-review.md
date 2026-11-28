# Codex review of this branch (before the push, 2026-11-09)

The user asked for `/codex:review` after staging and before pushing.

## Result: not completed, so nothing was reviewed

`/codex:review` (the Codex plugin 1.0.6 for Claude Code, native review of the working tree) ran in
the background after `git add`, with all 83 files of this branch staged. Its output, verbatim:

```
# Codex Review

Target: working tree diff

Review could not be completed because environment policy blocked repository access, including git
status. No changes were inspected; the required correctness verdict is therefore unverified. Please
provide the staged and unstaged diffs, untracked file contents, and applicable AGENTS.md files.
```

- **An earlier attempt failed the same way.** On 2026-11-08, Codex reviewed the separate
  `iro-autonomy` folder before it moved into this repo, and the policy blocked it there too.
- **The cause is the old laptop's application control,** which also blocked unsigned `.exe` files
  (HANDOFF.md, "The old laptop's restrictions"). It stopped Codex's sandbox from running commands
  in the repository. Nothing was done to get around it.
- **So no Codex verdict exists for this code.** Treat the change as unreviewed by Codex.

## What was checked instead (old laptop, Windows 11, Python 3.14)

- **iro-autonomy:** `python -m pytest` in `iro-autonomy/` gave 83 passed, run from its new place
  inside this repo. Before the move, the same suite passed on Python 3.14. A Python 3.12 run printed
  only passing tests but was stopped for low memory before its summary line.
- **edgewatch:** the full suite passed with the `--states` change. `tests/test_emotion.py` and
  `tests/test_emotion_fer.py` passed again on the staged tree.
- **Real models, end to end:**
  - `python -m iro laya-bench` ran with real edgewatch (both emotion models) and real Laya int8 on
    `handoff/assets/faces_test.mp4`;
  - `python -m iro doctor` timed Laya at 1.1-1.2 s per decision.
  - Reports are in `handoff/bench/`.
- **Files:**
  - `bash -n` passes on `iro-autonomy/scripts/install_pi.sh`;
  - the four binary assets are marked binary in `.gitattributes`;
  - the staged PDF is byte-identical to the original.

## To do on the new machine

Run the review there, where Codex's sandbox can read the repo:

```
/codex:review --base local-cpu-emotion-fer       # this branch's commit against its parent
```

Or use `/codex:adversarial-review` for a more probing read. These areas deserve the closest look:

| Area | Files |
|---|---|
| The arbiter's new `decider` source | `iro-autonomy/src/iro/body.py` |
| The decider's threading and single-slot mailbox | `iro-autonomy/src/iro/decider.py` |
| The Laya worker's pipe protocol and timeouts | `decider.py` (`LayaProcess`), `laya_worker.py` |
| The replay timing in the benchmark | `iro-autonomy/src/iro/laya_bench.py` |
| The installer's path detection | `iro-autonomy/scripts/install_pi.sh` |

Record the findings in this file.

## Second laptop (2026-11-10 and 11): still no Codex verdict on the code

The second laptop is the same model as the first, with the same application control.

- **`/codex:review` was blocked twice.** It ran once on 2026-11-10, on the two fixes that became
  commit 405c2c9, and once on 2026-11-11, on the vision-benchmark design. Both times it failed the
  same way. Its output on 2026-11-11, verbatim:

  ```
  # Codex Review

  Target: working tree diff

  Review could not be completed because environment policy blocked repository inspection. No changes were examined; the required verdict is therefore unverified, not an approval. Please provide the staged and unstaged diffs, untracked files, and applicable AGENTS.md instructions.
  ```

- **`/codex:adversarial-review` ran to completion** on 2026-11-11. Its prompt carries the diff, so it
  doesn't depend on the sandbox reading the repo. Its target was the working tree, which held only
  the design doc `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`. Its output,
  verbatim:

  ```
  # Codex Adversarial Review

  Target: working tree diff
  Verdict: approve

  No substantive blocking finding supported by this documentation-only change. Pi performance and colour-model suitability remain explicitly provisional; no implementation changes are present to assess.

  No material findings.
  ```

- **Claude's own `/code-review` stood in for the code.** It ran on 2026-11-10 over the two fixes and
  their surroundings, with 10 finder angles and a verifier per finding. The fixes were reworked
  after it, then committed as 405c2c9. The older bugs it found nearby are listed under "Known
  issues" in `handoff/README.md`.

**On the next machine:** try `/codex:review --base local-cpu-emotion-fer` first, for the iro code
and the areas in the table above. Where the sandbox is blocked, `/codex:adversarial-review --base
local-cpu-emotion-fer` may still work, because it sends the diff itself. That diff is large, since
the branch adds all of `iro-autonomy/`, so it is untested whether it fits.

## Second laptop (2026-11-12): the vision-benchmark code, still no Codex verdict

- **`/codex:adversarial-review` was blocked this time.** It ran over the working tree just before this commit:
  69 staged files, about 18,500 added lines (the benchmark's code and tests, the plan, `docs/VISION_BENCH.md`
  and `handoff/bench/vision-bench-2026-11-12/`). The diff was too large to travel in its prompt, as the design
  doc's did, so Codex tried to read the repo itself, and the policy stopped it. Its output, verbatim:

  ```
  # Codex Adversarial Review

  Target: working tree diff
  Verdict: needs-attention

  Review blocked: execution policy rejected read-only git commands, so I could not inspect the diff. The supplied file list and statistics cannot support substantive findings or shipping approval.

  No material findings.

  Next steps:
  - Provide the actual diff and relevant source context, or enable read-only repository inspection, then rerun the review.
  ```

- **Nothing was done to get around it,** so there is still no Codex verdict on the benchmark code.
- **What reviewed the code instead:**
  - **Per-task reviews:** each of the 14 build tasks got a fresh reviewer for spec and quality before the next
    task started, with fix rounds where needed.
  - **A whole-branch review** (Claude Opus) over all 14 tasks, run before the benchmark on purpose.
    - It found 2 Critical issues. EfficientNet-Lite0 and MobileNetV3 were normalised twice. The speed
      worker's memory sampler inflated p95 by 2.2–3.6×.
    - It also found 5 Important issues and some minor ones.
    - One fix wave followed, then a scoped re-review: every finding was addressed, with no new Critical or
      Important breakage. Its residual minors are ruled on in `vision-bench-rulings.md`.
  - **The full suite:** 256 passed, 3 skipped (edgewatch's `.venv`, on AC, with the fine-tuned models present).
  - **An adversarial reviewer argued against the recommendation.** Its points are fixed or listed in
    `docs/VISION_BENCH.md`, after its numbers were rerun.
- **On the next machine,** where Codex's sandbox can read the repo, run
  `/codex:review --base iro-autonomy-handoff` (this branch against its parent), or
  `/codex:adversarial-review --base iro-autonomy-handoff`. These areas deserve the closest look:

  | Area | Files |
  |---|---|
  | The timing worker and the conditions around each timed loop | `src/edgewatch/bench/vision_worker.py`, `vision_speed.py`, `sysmon.py` |
  | The Pi factor and the phases | `src/edgewatch/bench/vision.py` |
  | Detector matching and width bins | `src/edgewatch/bench/vision_metrics.py` |
  | The ONNX face decoders | `src/edgewatch/emotion/onnx_faces.py` |
  | The fine-tuning export and the quantizer's float check | `scripts/train_fer_cnn.py`, `src/edgewatch/emotion/quantize.py` |

  Record the findings in this file.

## Second laptop (2026-11-13): the fixes before the Pi run, still no Codex verdict

- **Both commands ran on the working tree of the fixes** (25 files) before commit 74948c6, and the policy
  blocked both from reading the repository. `/codex:review`, verbatim:

  ```
  # Codex Review

  Target: working tree diff

  Unable to assess the changes: the environment blocked all repository inspection commands. This verdict does not establish a code defect; please provide the staged and unstaged diffs plus untracked file contents for review.
  ```

  `/codex:adversarial-review`, verbatim:

  ```
  # Codex Adversarial Review

  Target: working tree diff
  Verdict: needs-attention

  Review blocked: execution policy rejected read-only git commands, so the working tree diff could not be inspected. The supplied summary alone cannot support approval or concrete code findings.

  No material findings.

  Next steps:
  - Provide the full working tree diff or enable read-only repository commands so the review can be completed.
  ```

  Its "needs-attention" means "not reviewed", not a finding. Nothing was done to get around the policy.
- **What reviewed the code instead:**
  - a fresh Claude reviewer on the four fixes (verdict "ready with fixes": one Important finding, throttling that
    ended inside a timed loop went unflagged, and minor ones), all fixed before 74948c6;
  - a second one on the person-check rows added afterwards (verdict "ready with fixes", all minor), fixed
    before they were committed;
  - the full suite, 280 passed, 3 skipped.

## Second laptop (2026-11-13, evening): IRO's run, still no Codex verdict

- **`/codex:adversarial-review` ran on the branch** after commit 27dcdf5 (IRO's Pi run, the tetrahedron drawing and
  `docs/VISION_BENCH.md`). The user asked for it before the push, though 27dcdf5 had already gone out. With a clean
  working tree it took the branch diff against `local-cpu-laya` (457 files), and the policy blocked it again.
  Verbatim:

  ```
  # Codex Adversarial Review

  Target: branch diff against local-cpu-laya
  Verdict: needs-attention

  Review blocked: execution policy rejected read-only git commands, so I could not inspect the diff against local-cpu-laya. The supplied file list and commit summary cannot support a ship assessment; no substantive findings were verified.

  No material findings.

  Next steps:
  - Provide the source diff against local-cpu-laya or enable read-only repository access, then rerun the review.
  ```

  "needs-attention" again means "not reviewed". Nothing was done to get around the policy.
- **What checked the work instead:**
  - every number in the new tables of `docs/VISION_BENCH.md`, section 2 ("On IRO's Pi 5"), compared by script
    against IRO's `vision_results.json`;
  - the two comparison tables, regenerated from the committed results by `checks/pi_vs_laptop*.py`;
  - the drawing, regenerated byte for byte by its generator.
  - The user chose to push without a Claude reviewer this time.

## Third laptop (2026-11-27): the cause found, the sandbox turned on, four real reviews

**The cause of every earlier block.** It was Codex's own setup, not Windows.
- A read-only test, three commands run through the plugin's rescue path, was refused on all three. Here is the first:

  ```
  exec_command failed: CreateProcess { message: "Rejected(\"`\\\"C:\\\\WINDOWS\\\\System32\\\\WindowsPowerShell\\\\v1.0\\\\powershell.exe\\\" -Command 'git status --short --branch'` rejected: blocked by policy\")" }
  ```

- Codex's sandbox log (`~/.codex/.sandbox/`) said "Windows sandbox selection: disabled".
- `codex doctor` reported `sandbox: restricted fs + restricted network · approval OnRequest` with `sandbox backend
  disabled`. So Codex's command policy refused every command it couldn't sandbox.
- The two earlier laptops' "application control" diagnosis had the same symptom, and probably this same cause.

**The fix.** With the user's OK (answer 7a), `~/.codex/config.toml` got:

```
[windows]
sandbox = "unelevated"
```

- **What it is:** Codex's restricted-token sandbox. It needs no admin, and its helpers are signed by OpenAI.
- **The checks:**
  - `codex sandbox -c 'windows.sandbox="unelevated"' -- git status` worked;
  - `icacls` on the repo, the profile and `.codex` showed no permission change before and after;
  - the plugin's rescue test then printed `## iro-companion...origin/iro-companion`, the HEAD commit and README.md's
    first lines.
- **To undo it,** delete those two lines.

**1. `/codex:adversarial-review`, run by the user before the fix.** No arguments; it reviewed the branch against
`local-cpu-laya`, 916 files. Verbatim:

```
# Codex Adversarial Review

Target: branch diff against local-cpu-laya
Verdict: needs-attention

Hold approval. The execution policy blocked read-only Git commands, and the supplied file list does not establish a line-level defect.

No material findings.

Next steps:
- Provide the unified diff from `git diff local-cpu-laya...HEAD` so the review can identify and verify material risks.
```

**2. `/codex:adversarial-review` of the design, after the fix.** It read the repository. Verbatim:

```
# Codex Adversarial Review

Target: working tree diff
Verdict: needs-attention

Block approval. The installer’s default camera path can bypass the 15 fps cap, existing units can lose their safety overrides, and the proposed benchmarks would miss both failures.

Findings:
- [high] The installer’s default USB camera path bypasses the live cap (docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md:188-197)
  The installer prefers a `/dev/v4l/by-id/*-video-index0` path. `OpenCVSource` treats any existing string path as a file (`camera.py:38`), so a working device symlink skips width, height, and fps negotiation and enters the file read path. Applying the cap behind the existing live-source check would leave the intended Pi camera uncapped, with delivered frame rate and latency governed by file pacing and the driver.
  Recommendation: Require explicit classification of live devices and regular files, including symlinks to character devices. Test through `open_camera` with the installer’s source form and a capture backend that ignores the requested fps.
- [high] Rerunning the installer can strip safeguards from an existing deployment (docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md:201-213)
  The new unit removes all overrides while the installer preserves existing laptop-profile selections. Both legacy profiles inherit enabled voice and the larger camera settings from `configs/emotion.yaml`. On restart, an upgraded unit can therefore produce spoken check-ins and run the higher-load laptop settings on the Pi. A legacy FER install also retains its MediaPipe dependency even though a rebuilt environment will omit it.
  Recommendation: Migrate known legacy profile values to their matching IRO profiles before replacing the unit, preserving the selected classifier and camera. Require explicit resolution of custom profiles before switching units and test both legacy upgrade paths.
- [high] An unreadable YOLO model can take down the face pipeline (docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md:169-175)
  The design handles an absent file, but the installer stages a Git LFS model by manual copy and checks only for absence. An LFS pointer or truncated copy passes that check and fails in `OrtDetector`’s `InferenceSession` constructor. If the enabled check is created during pipeline construction as proposed, that failure can prevent the mandatory face loop from starting.
  Recommendation: Handle model-load and inference failures at the optional worker boundary. Keep face processing active, expose the error and invalidate stale results in `/state`, and test a present but invalid ONNX file.
- [medium] The proposed measurements cannot establish live cadence under throttling (docs/superpowers/specs/2026-11-27-iro-companion-vision-settings-design.md:228-244)
  `laya-bench` calls `emotion bench`, which forces `camera.realtime_files=False` (`emotion/bench.py:81`). A wall-clock person worker then samples according to replay throughput, so switching profile paths does not reproduce live cadence. The separate real-time laptop runs use files and bypass the live cap. Neither path exercises the shared CPU load and capture behavior the design depends on when the Pi throttles.
  Recommendation: Treat Laya replay and deployment performance as separate checks. Define a later, authorized Pi acceptance run with the other services active, and set pass criteria for delivered fps, frame age, person-result freshness, and peak memory under sustained throttling.

Next steps:
- Revise the design and acceptance criteria before implementation approval. This review used repository inspection and did not run hardware tests.
```

Claude checked all four against the code, and all four held. They were folded into the design:
- the classification fix;
- the installer guard;
- the model loaded in the worker;
- the statement of what each measurement can show, and the IRO acceptance run.

**3. `/codex:adversarial-review` of the plan.** Verdict "needs-attention" with six findings:
- the guard must run before anything mutates;
- one profile must drive everything;
- a bad face model must stop the install;
- the cap could deliver two buffered frames at once;
- `iro doctor` had no "waiting for its first result" branch;
- the shutdown test accepted an unbounded join.

Verbatim:

```
# Codex Adversarial Review

Target: working tree diff
Verdict: needs-attention

Block implementation as written. The installer can leave IRO’s eyes unable to start, the cap can deliver back-to-back buffered frames, and `iro doctor` can fail during normal startup. The proposed tests miss these paths.

Findings:
- [high] The installer rejects stale configuration after changing the live checkout (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:970-980)
  Task 7 places the guard immediately before step 7, after pip has modified the existing edgewatch venv and model installation has run. An upgrade from the default legacy FER install can therefore fail the guard while leaving the old service and MediaPipe profile installed against the new dependency stack. The approved design explicitly retains the old MediaPipe package, which the old unit can still import on its next restart. The helper tests cannot detect this partial upgrade.
  Recommendation: Validate existing `iro.env` before the first install mutation. Add an installer-level test with stubbed commands that proves a rejected upgrade reaches no pip, model installation, or unit-writing step.
- [high] The installer can prepare a different profile from the one systemd starts (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:877-888)
  `install_pi.sh` derives `EMOTION_CONFIG` from `IRO_EMOTION` (default FER) and uses it for `emotion install`. It preserves an existing `iro.env`, and the proposed guard accepts either new profile without reconciling it with that choice. For example, a migrated `iro.env` selecting DeepFace passes a default rerun, but the FER install path does not fetch the DeepFace graph. The proposed model check also omits that graph. The installer can report success before the perception service fails to initialize its classifier.
  Recommendation: Resolve the effective profile before installing anything. Use that same selection for downloads, required model validation, and the rendered service environment. Test a rerun with an existing DeepFace selection and the default installer invocation.
- [high] Known-bad face models still allow a successful install (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:949-960)
  `model_check` always succeeds, including for YuNet and the selected FER classifier. The existing downloader accepts an existing destination when no expected size is supplied, so `emotion install` can leave a YuNet Git LFS pointer in place. The proposed test requires success with both a missing YuNet model and a FER pointer, although the pipeline initializes its face detector and classifier synchronously and either required model can prevent startup.
  Recommendation: Fail before installing the new units if any model required by the selected face pipeline is missing or a pointer. Keep the person model warning-only because its worker supports degraded operation. Include a hardware-free model initialization check.
- [medium] The cap can deliver two buffered frames at the same instant (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:330-335)
  At 15 fps, resume with a buffered frame 60 ms after `_next_due`. The proposed code delivers it and advances the deadline by 66.7 ms because the lateness is under one period. A second buffered grab at the same clock time is then eligible because it is only 6.7 ms before the new deadline, inside the 16.7 ms tolerance. The test uses a 500 ms stall, which always resets the schedule and misses this case.
  Recommendation: Enforce a minimum elapsed time since the last delivery alongside the schedule, and parameterize buffered stalls around the tolerance and reset boundary.
- [medium] `iro doctor` has no branch for a worker awaiting its first result (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:1053-1058)
  The asynchronous worker can be loading the model or running its first inference while `/state` already reports it enabled with no error. There is no result timestamp or age yet. The specified success branch either prints a misleading healthy line with unset values or raises if `ms_p50` is null, preventing subsequent doctor checks from running. The fixtures cover success, error, and disabled states only.
  Recommendation: Define the initial payload, report that the first result is pending, and format timing values only when present. Add a fixture for this normal startup state.
- [medium] The shutdown test accepts an unbounded worker join (docs/superpowers/plans/2026-11-27-iro-companion-vision-settings.md:489-496)
  The detector sleeps for one second and the test allows `close()` 2.5 seconds. A plain unbounded `join()` passes, even though a stuck native inference would then prevent `EmotionPipeline.run()` from completing shutdown. The same test also accepts a `close()` that returns without signaling the worker.
  Recommendation: Gate fake inference on an event, assert that `close()` returns while inference remains blocked, then release it and verify that the worker exits without processing a pending frame.
```

All six held, and all six were folded into the plan and the design (commit `0395bb3`).

**4. `/codex:review` of the staged work (Tasks 2-8).** Verbatim:

```
# Codex Review

Target: working tree diff

The installer can accept a profile path that systemd cannot open, and the frame-rate cap can produce recordings with incorrect playback timing. The new benchmark also changes the timeline of higher-frame-rate footage rather than sampling it at the target rate.

Full review comments:

- [P2] Report the capped frame rate to the emotion recorder — C:/Users/TEMP.NUNET.000/Desktop/iro/edgewatch/src/edgewatch/camera.py:59-66
  When a camera ignores the 15 fps request and reports 30 fps, `_read_capped()` delivers about 15 frames per second but `cam.fps` still reports 30. `emotion record` uses `cam.fps` as the output video's frame rate, so a one-minute IRO recording plays back in about 30 seconds and distorts event timing when replayed.

- [P2] Preserve the clip timeline when benchmarking at 15 fps — C:/Users/TEMP.NUNET.000/Desktop/iro/edgewatch/handoff/bench/iro-companion-2026-11-27/realtime_iro.py:28-29
  For a 30 fps eldercare clip, `camera.file_fps=15` plays every source frame at half speed instead of sampling the clip at 15 fps. Since tracking, classification, and person checks use media time, this changes how often they run relative to the activity in the scene. Downsample clips above 15 fps without changing their duration so the benchmark represents IRO's live camera.

- [P2] Validate the exact profile path that systemd will use — C:/Users/TEMP.NUNET.000/Desktop/iro/edgewatch/iro-autonomy/scripts/install_checks.sh:29-30
  After unquoting the value, this parser strips whitespace that systemd preserves inside quotes. For example, `IRO_EMOTION_CONFIG="configs/iro_fer.yaml "` passes the preflight, and the installer verifies the real profile, but the service receives a path with a trailing space and fails to start. Preserve whitespace inside quotes so validation rejects the same path the service would use.

- [P3] Use the Windows runtime bootstrap in the benchmark — C:/Users/TEMP.NUNET.000/Desktop/iro/edgewatch/handoff/bench/iro-companion-2026-11-27/realtime_iro.py:61-61
  On Windows machines with the older Visual C++ runtime documented by the repository, importing ONNX Runtime 1.31 directly can crash before the benchmark runs. Use `edgewatch.winrt.import_onnxruntime()` to retrieve the version so the benchmark gets the same DLL preload as the pipeline ([CLAUDE.md:65–67](CLAUDE.md#L65-L67)).

- [P3] Give the post-install doctor check the body's Edgewatch path — C:/Users/TEMP.NUNET.000/Desktop/iro/edgewatch/iro-autonomy/systemd/iro-body.service:14-14
  When the installer selects a checkout other than `~/edgewatch`, the body service now gets the correct override, but the printed `iro doctor` command still uses the default path. Its Laya check can therefore report a missing model or test a different checkout from the one the body actually uses. Pass the selected path to the doctor command too.
```

All five held:
- The camera, quoting and doctor-path findings were fixed in the final fix wave (`3e92563`).
- The two about the measurement script were taken into Task 9 before it ran (`45c5571`).
- The final whole-branch review on Opus ran beside it. Its findings and the fix wave are in
  `iro-companion-rulings.md`.

**On the next machine:** check Codex's sandbox selection first (`codex doctor`, or `~/.codex/.sandbox/*.log`). If it
says disabled, Codex can't run anything in the repo, so make the same config change, with the user's OK.
