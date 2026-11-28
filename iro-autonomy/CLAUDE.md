# iro-autonomy: notes for Claude Code

This folder lives inside the edgewatch repo, on branch `iro-companion`. Start from
`../handoff/README.md`, which records the state at the end of the latest session (2026-11-27), as well as
the earlier ones.

Autonomy for the IRO companion robot: edgewatch (eyes), a body service (boards, reflexes, arbiter,
agent bridge) and a ZeroClaw agent on a local model (brain), with teleop always in charge.
README.md has the process map, rules and what is verified.

- **Tests:** in this folder, `python -m pytest` (its own venv: `pip install -e ".[test]"`). They
  need no hardware, camera, model or ZeroClaw. Standard library only; Python 3.11+.
- **Run on a laptop:** `python -m iro --backend sim body`, then `python -m iro say "..."`,
  `python -m iro state` and `python -m iro teleop`.
- **The robot's code is not here.** `~/pi` (Vaidehi's drivers, Director, scenes, firmware) lives on
  the Pi. `src/iro/backend/pi.py` is the only file that touches it and was written from the
  architecture PDF. `python -m iro doctor` on the robot prints the real signatures; fix mismatches
  there and nowhere else.
- **One owner of the boards.** Only the body service may import the ~/pi drivers. Everything else
  (MCP server, teleop, scripts) goes through the control API on 127.0.0.1:8770.
- **Safety defaults stay on:**
  - `arbiter.allow_agent_drive = false` until IRO has wheel-drop and distance sensing;
  - stop is always allowed;
  - teleop always wins.

  Don't weaken these without the user asking.
- **ZeroClaw:** the config template is `configs/zeroclaw.toml`, written against
  github.com/zeroclaw-labs/zeroclaw at commit a0c90482e (docs/book/src: channels/webhook.md,
  tools/mcp.md, security/autonomy.md). ZeroClaw's binaries couldn't run on the first laptop
  (application control), so it is untested at runtime.
- **edgewatch** (the parent folder: this repo, branch iro-companion) runs the eyes, with either
  emotion model (`IRO_EMOTION_CONFIG`: `configs/iro_fer.yaml`, the default, or `configs/iro_deepface.yaml`).
  IRO's vision settings live in those two profiles, not in `--set` overrides in
  `systemd/iro-perception.service`, which passes none. Its venv also runs Laya for the decider
  (`laya_worker.py`). edgewatch's IRO-specific pieces are:
  - `emotion bench --states`, used by `python -m iro laya-bench`;
  - the two IRO profiles;
  - the person check (`src/edgewatch/emotion/person.py`);
  - the live-camera cap (`camera.enforce_fps`);
  - `emotion verify` (2026-11-27).
- **The decider** (`decider.py`): zero-shot Laya is a poor 25-way chooser (it matches words), so it
  picks from short menus, and an unsure answer falls back to the reflex table. Change the menus,
  `min_probability` or `never` only with `laya-bench` numbers. Tests set `decider.log = ""`; never
  let them write to `~/.local/share/iro`.
- **Commits:** commit only when the user asks. Use LF line endings.
