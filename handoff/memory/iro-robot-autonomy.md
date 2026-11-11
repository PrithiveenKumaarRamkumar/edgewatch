---
name: iro-robot-autonomy
description: "User's IRO robot (Oka Mushroom Mori replica) and its autonomy code in edgewatch/iro-autonomy — the architecture the user chose, what is verified and what is not, and the vision-benchmark direction (branch iro-vision-bench, design awaiting approval)"
metadata:
  type: project
---

**IRO** is the user's replica of One Kind Artifact's Oka Mushroom Mori companion robot: Pi 5 + two ESP32s (BODY: Roomba wheels, head lift, head turn; EYES: two round screens), Arducam OV9782 USB camera, two INMP441 I2S mics, MAX98357A speaker. Its teleop software (`~/pi`, Vaidehi's version, 25 scenes) lives only on the robot; documented in `handoff/assets/IRO_Architecture_pi.pdf`.

**Scope the user agreed:** autonomy with a manual teleop override; IRO stays **sounds-only** (no speech, no conversation).

**Architecture the user chose** (code: `iro-autonomy/` inside edgewatch, branch `iro-autonomy-handoff`, which `iro-vision-bench` contains; 89 tests since commit 405c2c9, 2026-11-10, fixed a racy bridge test and relative config paths):
- eyes = edgewatch emotion profile, switch `IRO_EMOTION_CONFIG` between FER-Plus (lighter, default) and deepface (user prefers its wider score spread);
- body service (127.0.0.1:8770) owns the boards; reflexes <0.2 s; arbiter stop > teleop > agent > decider > reflex;
- Laya decider picks a scene from short per-situation menus (zero-shot Laya is a poor 25-way chooser — it matches words); top probability <45% → reflex table's scene;
- optional ZeroClaw agent on local Ollama, off the reaction path (est. 20–45 s/turn, never measured).

**Not verified anywhere:** anything on IRO itself (`backend/pi.py` written from the PDF — run `python -m iro doctor` on the robot first), ZeroClaw at runtime, Pi 5 speeds, MediaPipe wheel on the Pi, real-mic voice direction. No Codex review exists for this code: `/codex:review` was blocked by application control on both laptops (`handoff/codex-review.md`); `/codex:adversarial-review`, which embeds the diff in its prompt, did run on the second laptop, but only on the vision design doc.

**Known issues not fixed yet** (found by `/code-review` on 2026-11-10; details in `handoff/README.md`): `systemd/iro-body.service` doesn't pass the installer's edgewatch checkout as `decider.edgewatch_dir` (fix before installing on IRO); `laya-bench --every 0` replays missing or stale states; `LayaProcess.close()` never closes the stdout pipe; `laya-bench` needs edgewatch installed in `decider.python`. The IRO installer builds edgewatch on apt's OpenCV (4.6 on Bookworm), which may not run YuNet's 2023mar model.

**User's direction from 2026-11-10:** next milestone is a *stationary companion* (notices a person, looks toward them, responds appropriately, knows when to stay quiet; driving only later). First an **indicative vision benchmark — memory, latency, accuracy — to agree which vision models best fit IRO's Pi 5** and its existing architecture; the user then creates a separate branch for the milestone (their roadmap: one service + arbiter, safe motion, social attention, behaviour policy, listening, consent-based mobility, memory/evaluation). Much of that roadmap's steps 1/3/4 already exists in iro-autonomy (unverified on the robot); safety (step 2) and mobility (step 6) do not. The user's words, verbatim: `handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md`.

**The benchmark's design:** `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md` on branch `iro-vision-bench` (+ two research notes beside it). As of 2026-11-11 it is **not approved**: nothing built. Next: the user approves (or changes) it → superpowers:writing-plans → build on iro-vision-bench. User's answers: no Pi for a while, no second labelled set for now, IRO works within ~2 m.

**Next steps the handoff lists:** (0) the benchmark above; (1) set up + record each new machine's speed; (2) labelled webcam clip of the user acting emotions — ask before turning on the camera; (3) on IRO: doctor, fix pi.py, calibrate, time Laya; (4) collect operator teleop data, fine-tune Laya with PyTorch.

**Why:** the user is moving IRO from teleoperation to autonomy across sessions and machines.
**How to apply:** start from `handoff/README.md`; change menus / `min_probability` / `never` only with `laya-bench` numbers. Rules: [[user-work-rules]]. Uses [[edgewatch-project]].
