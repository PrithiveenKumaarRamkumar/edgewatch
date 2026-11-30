---
name: user-work-rules
description: "How the user wants Claude to work on edgewatch / IRO — commits, measuring, webcam/mic, robot safety defaults, privacy, line endings, security policy"
metadata:
  type: feedback
---

Rules the user set (prompt.txt and handoff/README.md, carried over from the first laptop; confirmed again 2026-11-10):

- **Commit or push only when asked.** Each new direction gets its own new branch.
- **Measure before claiming,** and write the conditions next to every number (AC or battery and charge, threads, model variant, CPU load).
- **Never switch on the webcam or microphone without asking first** — not even for a quick test. Enumerating devices is fine; opening them is not.
- **Robot safety defaults stay on** unless the user asks: `arbiter.allow_agent_drive = false`, stop always allowed, teleop always wins.
- **Control API stays on 127.0.0.1.** Secrets never go in git (webhook secret lives in `~/.config/iro/webhook_secret`).
- **Keep the GitHub repo private:** `handoff/assets/` holds unlicensed weights (FER-Plus) and footage of people.
- **LF line endings** for Python, YAML, shell and TOML.
- **Never work around security policies** (application control etc.). Stop only processes you started.
- **Ask before any single download over 2 GB,** or when disk or network looks tight. Wait for a go-ahead before long benchmarks or big changes.
- **On IRO's Pi, develop only in `~/pi_prithiveen`** (asked 2026-11-13, verbatim: "create a copy of the pi folder and name it pi_prithiveen and make all the development on pi_prithiveen so that it does not disturb the existing working architecture"). `~/pi` is the working teleop (Vaidehi's version), `~/pi2` is Jay's. My reading of "does not disturb": also leave `~/robot-venv` (the original's venv, outside `~/pi`) and the ESP32 firmware alone (flashing changes the robot for every version), and don't run the copy while teleop/companion holds the boards or camera; ask first if a change needs any of those.
- **Keep the remote branches up to date with the work** (2026-11-13, verbatim: "commit the tetrahedra drawing and keep the remote branch up to date with the work and then keep going with the IRO vision bench as it is important for getting our answers to continue with development of IRO companion"). Standing approval for this stream of work: commit benchmark work to `iro-vision-bench`, push, then merge it into `iro-companion` and push. New directions still get a new branch.
- **Ask multi-part decisions as numbered plain text** (2026-11-13): for the consensus questions the user declined the multiple-choice dialog, said "ask me the questions again", and answered the plain-text version with "1a, 2a, 3a". Number the questions, letter the options, mark the recommendation, and put the evidence beside each. **A declined dialog's selections can still be what the user meant:** on 2026-11-14 they pasted that dialog's record (Q3: "Keep both switchable") and, when Claude flagged that it differed from "3a", replied "mismatch to settle: confirm option "Keep both switchable"". When two answers to the same question disagree, flag it and ask; don't assume the later one wins.
- **Git on IRO is allowed since 2026-11-29** (verbatim: "Git is allowed to be setup in IRO."). It is fed from the laptop (a bundle, then `git push` with `updateInstead`). Commits and pushes to GitHub still happen only on the laptop. The earlier rule, kept for the record:
- **No git on IRO** (2026-11-13, until 2026-11-29, verbatim: "don't use IRO's git use the git in this laptop only to commit and push to my repo"). IRO's files are tracked only in the laptop's edgewatch repo (branch `iro-companion`, folder `iro-robot/`); move files to and from IRO with tar/scp/rsync over SSH, never `git init`/`clone`/`commit` on the Pi (the runbook's `git clone` of a bundle is replaced by `git archive | ssh ... tar -x`).
- **Use the superpowers skills where they apply** (asked 2026-11-27, "use obra superpowers as required"): brainstorming, then a design, then the user's approval, then a plan, the user's approval, subagent-driven execution, and verification before any claim. Use Codex's reviews where they help. The user asked for `/codex:adversarial-review` (they typed "/codex:a"); Claude ran it on designs and plans, and also ran `/codex:review` on code.
- **On a temporary Windows profile, push before every sign-out** (the user's answer 1b, 2026-11-27).
- **Every agent on Opus 5.5, and Codex's adversarial review wherever necessary** (2026-11-29, verbatim: "Strictly use Opus5.5 for all agents and make sure to use codex adversial review wherever necessary").
  - Pass `model: "opus"` on every Agent call.
  - `codex:adversarial-review` can't be started by Claude (the Skill tool refuses it), so give the user the exact `/codex:adversarial-review --background --base <commit> <focus>` line to type.
- **No interrupt stops for approval during IRO's bring-up** (2026-11-29). Decide by recommendation, and document every choice with its alternatives and "(recommended)" (the design D1-D21, `handoff/iro-bringup-rulings.md`). Stop only to tell the user before edgewatch runs on IRO's camera. Keep runs short until IRO has a cooler.
- **Sessions end with a handoff in the repo** (asked 2026-11-11): the next session may run on another machine with no memory, so push everything it needs — design docs, research notes, benchmark reports, copies of these memory notes (`handoff/memory/`), the user's requests verbatim (`handoff/requests/`) — and update `handoff/README.md` and `prompt.txt`.

**Why:** these were in force across all earlier sessions; the webcam and safety rules protect the user's privacy and a physical robot.
**How to apply:** check this list before any commit, download, camera/mic use, or change to arbiter defaults. Related: [[iro-robot-autonomy]], [[second-laptop]].
