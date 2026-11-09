---
name: iro-robot-autonomy
description: User's IRO robot (a replica of One Kind Artifact's Oka Mushroom Mori), its ~/pi architecture PDF, and the iro-autonomy repo (edgewatch eyes + body service + ZeroClaw local-model brain + teleop override) created 2026-11-07
metadata:
  type: project
---

**IRO:** the user's replica of the Oka Mushroom Mori companion robot.
- Hardware: a Pi 5 and two ESP32s. BODY drives the Roomba wheels, the head lift and the head turn;
  EYES drives two round screens.
- Architecture doc: C:\Users\ramkumar.pri\Downloads\IRO_Architecture_pi 1.pdf. It describes ~/pi
  (Vaidehi's version, as installed 2026-11-02) and treats Jay's ~/pi2 as a separate program; only
  one can run at a time because each flashes its own firmware.
- The ~/pi code is only on the robot, not on this laptop.

**iro-autonomy repo** (C:\Users\ramkumar.pri\iro-autonomy, created 2026-11-07, git init, nothing
committed yet):
- It implements the split the user chose:
  - edgewatch branch local-cpu-emotion owns the camera;
  - a body service owns the boards, runs the reflexes and the arbiter (teleop > agent > reflex), and
    has an HMAC webhook bridge;
  - a ZeroClaw agent on a local Ollama model acts through MCP tools;
  - teleop always overrides.
- 68 tests pass. It was live-tested against the real edgewatch with the sim backend.
- Voice direction was added the same day (doa.py, GCC-PHAT on the two head mics). It is off until
  calibrated on the robot.
- Direction agreed 2026-11-07: IRO stays sounds-only, with no conversation. The user leans toward
  edgewatch + reflexes + Laya for fast decisions, with the local LLM (ZeroClaw) off the reaction path
  because of its 15-45 s latency.
- 2026-11-08: added a Laya decider (decider.py, laya_worker.py in edgewatch's venv) and
  `python -m iro laya-bench --emotion deepface|fer|both`; 83 tests.
  - Eyes: edgewatch branch local-cpu-emotion-fer, model chosen by IRO_EMOTION_CONFIG (default FER-Plus).
  - The user finds deepface's score spread better and FER lighter. On the face test video, top
    probability was 0.71 (deepface) vs 0.86 (FER).
  - Zero-shot Laya matched words on a 25-way choice, so it picks from short per-situation menus.
    Below 45% it falls back to the reflex table.
  - edgewatch change, uncommitted: `emotion bench --states`.
- Not yet run on IRO. backend/pi.py was written from the PDF, so the first step on the robot is
  `python -m iro doctor`.

**Related:**
- ZeroClaw clone: C:\Users\ramkumar.pri\zeroclaw\zeroclaw (zeroclaw-labs master a0c90482e). Its
  binaries can't run on this laptop ([[windows-old-vcruntime]]).
- Earlier, saras_ai_robot_v2 (C:\Users\ramkumar.pri\saras\saras_ai_robot_v2, a Claude Code + MCP
  robot-car starter) was judged incompatible with IRO's serial protocol as-is.

**Why:** the user is moving IRO from teleoperation to agentic autonomy across sessions.
**How to apply:** start from the "Verified, and not yet" section of the iro-autonomy README. Keep
`allow_agent_drive` off until the safety sensors exist. Commit only when asked. Uses
[[edgewatch-project]].
