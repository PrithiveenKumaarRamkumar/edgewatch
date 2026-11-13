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
