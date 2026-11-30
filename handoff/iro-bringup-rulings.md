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
  findings went through fix rounds, each followed by a scoped re-review. A final whole-branch review comes last.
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
  | `4f3d176`, `1f4822b` | Task 5: `iro_send.py` |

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

    **Why:** the helper runs over a flaky link tomorrow. **Cost if wrong:** a larger fix diff.
15. **Ruling** (the user's instruction, 2026-11-29): from then on, every agent runs on Opus 5.5.
    - The Sonnet reviewer running on Task 5 was stopped, and its review rerun on Opus.
    - Fix rounds now go to a fresh Opus implementer that carries the brief, the report file and the findings, instead
      of resuming a Sonnet one.
    - The work built or reviewed earlier on Sonnet or Haiku gets Opus coverage from the final whole-branch review.

    **Cost if wrong:** none.
16. **Ruling:** Codex's adversarial review can't be started by Claude (the command is for the user to type), so the
    user was given the exact `/codex:adversarial-review --background --base ebaef18 …` line. Its findings are folded
    in, with rulings, when they arrive. **Cost if wrong:** none.

## Minors still open

Each was reviewed and judged not to block the work. The final whole-branch review triages them again.

- **`iro-robot/README.md`:** one line over the wrap width; the "short demo runs until the cooler" constraint isn't in
  its rules list (it is in the design and the runbook).
- **The installer:**
  - `$WORKSPACE` is guarded but not normalised (it only matters with `IRO_AGENT=1`);
  - `C:/` counts as absolute on Linux too (contrived);
  - the static no-sudo test misses `echo "$(true; sudo id)"` (no such line exists);
  - its `trap … EXIT` would replace another EXIT trap (there is none);
  - `backend/pi.py`'s error text still says "the ~/pi folder".
- **edgewatch:**
  - `pipeline.py` keeps `t`, `source`, `finished` and `frames` on one long line;
  - `frame_wall` is set only in `run()`, by design.
- **`iro acceptance`:**
  - clearing leftover backstops would also clear one belonging to a concurrent run (two runs at once is unlikely);
  - a leftover whose stop failed is still reported as "stopped";
  - a warning added after `finish()` raised goes to the report, not stderr;
  - a few-bytecode signal window at the top of the `finally` (the backstop covers it).
- **`iro_send.py`:**
  - the protected-folder check compares names and doesn't follow links on IRO;
  - a REMOTE that is an existing folder is refused only at the rename;
  - `sync -- FILE` is untested on Linux (if it fails, the copy stops before the rename and keeps the `.part`).

## On IRO (2026-11-30)

Filled in as the runbook (`handoff/iro-bringup-runbook.md`) runs.
