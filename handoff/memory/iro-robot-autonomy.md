---
name: iro-robot-autonomy
description: "User's IRO robot (Oka Mushroom Mori replica) and its autonomy code in edgewatch/iro-autonomy — the architecture the user chose, what is verified and what is not, and the vision benchmark (branch iro-vision-bench: built and run 2026-11-12; recommendation in docs/VISION_BENCH.md awaiting the user's consensus)"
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

**Not verified anywhere:** anything on IRO itself (`backend/pi.py` written from the PDF — run `python -m iro doctor` on the robot first), ZeroClaw at runtime, Pi 5 speeds, MediaPipe wheel on the Pi, real-mic voice direction. No Codex review exists for this code or the benchmark code: `/codex:review` was blocked by application control on both laptops (`handoff/codex-review.md`); `/codex:adversarial-review`, which embeds the diff in its prompt, ran on the second laptop only for the small design-doc diff and was blocked on the 18,500-line code diff (2026-11-12).

**Known issues not fixed yet** (found by `/code-review` on 2026-11-10; details in `handoff/README.md`): `systemd/iro-body.service` doesn't pass the installer's edgewatch checkout as `decider.edgewatch_dir` (fix before installing on IRO); `laya-bench --every 0` replays missing or stale states; `LayaProcess.close()` never closes the stdout pipe; `laya-bench` needs edgewatch installed in `decider.python`. The IRO installer builds edgewatch on apt's OpenCV (4.6 on Bookworm), which may not run YuNet's 2023mar model.

**User's direction from 2026-11-10:** next milestone is a *stationary companion* (notices a person, looks toward them, responds appropriately, knows when to stay quiet; driving only later). First an **indicative vision benchmark — memory, latency, accuracy — to agree which vision models best fit IRO's Pi 5** and its existing architecture; the user then creates a separate branch for the milestone (their roadmap: one service + arbiter, safe motion, social attention, behaviour policy, listening, consent-based mobility, memory/evaluation). Much of that roadmap's steps 1/3/4 already exists in iro-autonomy (unverified on the robot); safety (step 2) and mobility (step 6) do not. The user's words, verbatim: `handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md`.

**The vision benchmark** (branch `iro-vision-bench`). The user approved the design on 2026-11-11 (`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`, all of "Claude's calls"). It was built from the 17-task plan with subagent-driven development (per-task reviews, a whole-branch review, one fix wave). On 2026-11-12 C5/C6 were trained and it ran on the second laptop: results in `handoff/bench/vision-bench-2026-11-12/`, write-up `docs/VISION_BENCH.md`, and Claude's decisions in `handoff/vision-bench-rulings.md`.

- **Proposed, waiting for the user's consensus** (`docs/VISION_BENCH.md` section 7; ask them first):
  - YuNet at score 0.7, not 0.9, by default. RetinaFace mv1_0.25 at 0.7 is an equal candidate the Pi run settles; at the sizes the pipeline keeps they tie.
  - Drop MediaPipe: it finds faces only within ~1 m.
  - Set together: `opencv_threads=1` (35–40% less CPU per frame) and `min_face_px=34` (40 caps the reach at 1.7 m with a 70° lens).
  - The person check is YOLOv8n 320, twice a second, on 1 thread.
  - `camera.fps=15` or a detection-rate limiter, because detection runs on every frame.
  - Keep FER-Plus: 92.1% where FER2013 and FER+ agree, and right 91% at the decider's 0.5 gate against 55% for deepface; no leakage. Retire deepface, whose wide score spread is overconfidence. The trade-off: FER-Plus misses about a third of sad faces.
  - Stay on fp32.
- **Before the Pi run, if the user agrees:**
  - Linux peak memory from `VmHWM`;
  - C5's int8 stem kept float (its int8 copy is broken at 17%);
  - real-time e2e rows;
  - wording fixes.
  - The Pi run itself waits until the user connects to IRO directly or remotely; IRO's camera settings come then.
- **The user's framing:** this branch is only the benchmark. After the consensus they create the next branch, for IRO as a companion. User's answers: no Pi for a while, no second labelled set for now, IRO works within ~2 m.

**Next steps the handoff lists:** (0) the consensus above, then the Pi-run fixes and the Pi run; (1) set up + record each new machine's speed; (2) labelled webcam clip of the user acting emotions, and a no-person room recording at YuNet 0.7 vs 0.9 — ask before turning on any camera; (3) on IRO: doctor, fix pi.py, calibrate, time Laya; (4) collect operator teleop data, fine-tune Laya with PyTorch.

**Why:** the user is moving IRO from teleoperation to autonomy across sessions and machines.
**How to apply:** start from `handoff/README.md`; change menus / `min_probability` / `never` only with `laya-bench` numbers. Rules: [[user-work-rules]]. Uses [[edgewatch-project]].
