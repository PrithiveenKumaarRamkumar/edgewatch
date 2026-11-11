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
- **Sessions end with a handoff in the repo** (asked 2026-11-11): the next session may run on another machine with no memory, so push everything it needs — design docs, research notes, benchmark reports, copies of these memory notes (`handoff/memory/`), the user's requests verbatim (`handoff/requests/`) — and update `handoff/README.md` and `prompt.txt`.

**Why:** these were in force across all earlier sessions; the webcam and safety rules protect the user's privacy and a physical robot.
**How to apply:** check this list before any commit, download, camera/mic use, or change to arbiter defaults. Related: [[iro-robot-autonomy]], [[second-laptop]].
