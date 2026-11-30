---
name: third-laptop
description: "The third laptop (used 2026-11-27): Surface Laptop 3 like the others, but signed in with a TEMPORARY Windows profile (C:\\Users\\TEMP.NUNET.000; the real profile ramkumar.pri is flagged corrupted), so sign-out deletes everything in it; unsigned .exe still blocked; Codex's Windows sandbox turned on so Codex can read the repo; measured speeds"
metadata:
  type: project
---

**This note describes the third laptop, not the machine reading it.** Survey the new machine yourself (`prompt.txt`, step 3), and keep this note for comparing numbers.

Surveyed 2026-11-27:
- **Hardware:** Microsoft Surface Laptop 3, i7-1065G7 (4 cores, 8 threads), 15.6 GB RAM, Intel Iris Plus (no NVIDIA).
- **Windows:** 11 Enterprise 26100, managed, domain NUNET. C: had 79 GB free.
- **Software:**
  - Python 3.14.10 only, installed per-user;
  - Git 2.56.1 with Git LFS 3.8.1;
  - Node 26;
  - Codex CLI 0.172.0;
  - VC++ runtime 14.50.
- **Long paths:** off.
- **Devices present, enumerated only and never opened:** Surface Camera Front, Surface IR Camera Front, and a Realtek microphone array.

**Temporary profile, the big one.** `Win32_UserProfile` showed `C:\Users\TEMP.NUNET.000` as Temporary (status 1) and the real `C:\Users\ramkumar.pri` as Corrupted (status 8, with a `.bak` key in ProfileList).
- **What sign-out deletes:** the checkout, the venvs, `~/.claude`, `~/.codex`, Downloads, and the per-user Git, Python, Node, Codex and Claude Code installs.
- **The user chose to stay in it** (answer 1b) and to push before every sign-out.
- **The real fix** is IT repairing the profile, which needs admin rights.

**Restrictions, measured here:**
- **Blocked:** Git Bash's `sort`, `timeout` and `tar` give "Permission denied". The venv's `pip.exe` launcher gives "Permission denied" too, so unsigned `.exe` files are blocked; llama.cpp binaries, which are unsigned, almost certainly are as well. Use `python -m`.
- **Not the cause:** WDAC user mode is off (0), Smart App Control is off, and AppLocker is configured but its log shows no recent blocks. The blocker is probably Defender or endpoint security. Don't work around it.
- **Git Bash path conversion:**
  - prefix `git show <ref>:<path>` with `MSYS_NO_PATHCONV=1`;
  - run `powercfg /getactivescheme` from PowerShell, because Git Bash turns `/getactivescheme` into a path.

**Codex:**
- **Before the fix:** every command Codex ran in the repo was "Rejected … blocked by policy". The cause was Codex's own setup, not Windows. Its sandbox log said "Windows sandbox selection: disabled", and `codex doctor` showed `sandbox backend disabled`.
- **The fix:** with the user's OK (answer 7a), `~/.codex/config.toml` got `[windows] sandbox = "unelevated"`. That is Codex's restricted-token sandbox, which needs no admin; its helper programs are signed by OpenAI.
- **After the fix:** `git status`, `git log` and README reads ran through the plugin, and `icacls` showed no change to folder permissions. To undo it, delete those lines.
- **Since then:** `/codex:review` and `/codex:adversarial-review` both read the repo, and both found real issues. The record is in `handoff/codex-review.md`.

**Network:** the Git LFS pull of `models/` (3.26 GB) took 4 min 25 s, about 12 MB/s.

**Memory:** Claude Code killed a background job that ran both test suites at once, with about 4 GB free and Chrome holding 4.5 GB. Run the suites one after the other, close Chrome before long jobs, and never restart a killed job without asking.

**Measured on 2026-11-27, on AC, Balanced plan, with the venvs pinned to the second laptop's versions:**

| Check | Result |
|---|---|
| edgewatch tests, before the work (iro-companion, 9c2f911) | 280 passed, 3 skipped, 161 s wall |
| edgewatch tests, after the work (45c5571) | 316 passed, 3 skipped, 253 s (277 s on the same code just before it was committed as 3e92563) |
| iro-autonomy tests | 89 before, 126 after |
| `laya check --model laya-en-fp32 --limit 3` | PASS, 12 of 12 rows |
| `iro doctor` | Laya int8 on 2 threads, 758-1039 ms per decision |
| `laya-bench` with the laptop profiles | Laya p50 787 / 798 ms; same answers as the first laptop |
| emotion bench | deepface 23.7 fps, FER-Plus 40.6 fps (second laptop: 11.5 / 22.4, on battery) |

The IRO profiles' real-time runs are in `handoff/bench/iro-companion-2026-11-27/`.

**Why:** the profile and policy limits cost detours and can lose work.
**How to apply:** check the profile type first on a managed Windows machine; run everything as `python -m`; for Codex, check its sandbox selection. Related: [[user-work-rules]], [[edgewatch-project]], [[second-laptop]].

**2026-11-29 and 30 (IRO's bring-up from this laptop):**
- **The SSH key is this laptop's own:** `~/.ssh/iro_ed25519`, labelled `third-laptop-iro`, fingerprint
  `SHA256:EckT4//+LqvOH7r9v4MAcUDZqcEnyH7ye1ko7/XRITc`. The user authorized it through Pi Connect, and a new machine
  needs its own.
- **mDNS:** `iro.local` failed to resolve once over the hotspot, so `HostName 10.129.155.80` served for the session.
- **Tunnels:** stopping a background `ssh -N -L` task leaves `ssh.exe` holding the port. Stop it by its pid.
- **Blocked:** Git Bash's `timeout` is blocked here as well as `sort`.
- **Copy speed:** `iro_send.py` copied the 805 MB of models at about 1.5 MB/s over the hotspot (9 min), and the
  installer's pip downloads took 23.5 min, with pip retrying the drops.

