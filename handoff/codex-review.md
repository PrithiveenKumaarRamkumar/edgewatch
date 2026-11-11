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
