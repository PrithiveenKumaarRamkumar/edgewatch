# Handoff: IRO on edgewatch, state as of 2026-11-11

First written on 2026-11-09, at the end of the Claude Code sessions on the first laptop. Updated on
2026-11-11, at the end of the sessions on the second laptop. Both were Surface Laptop 3s running
Windows 11, and neither should be assumed available. Everything needed from them is in this branch,
`iro-vision-bench`, or named below with how to get it again.

Read in this order:
1. this file;
2. [`../HANDOFF.md`](../HANDOFF.md): edgewatch itself (the fall pipeline, Laya, the emotion profile,
   measured numbers, the first laptop's restrictions);
3. [`../iro-autonomy/README.md`](../iro-autonomy/README.md): the robot side (process map, arbiter,
   decider, install on the Pi, verified vs not);
4. the two `CLAUDE.md` files (repo root and `iro-autonomy/`);
5. the vision-benchmark design,
   [`../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`](../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md),
   and the user's own words behind it,
   [`requests/2026-11-10-vision-benchmark-and-roadmap.md`](requests/2026-11-10-vision-benchmark-and-roadmap.md);
6. [`codex-review.md`](codex-review.md) and the notes in [`memory/`](memory/).

## Where things stand (2026-11-11)

- **The open task is a vision benchmark.**
  - **What the user asked for:** an indicative benchmark of memory, latency and accuracy for the
    vision models that could run on IRO's Pi 5, then an agreed choice of the models that fit its
    existing architecture.
  - **After that:** the user will create a separate branch for their next milestone, a stationary
    companion that notices a person, looks toward them, responds appropriately and knows when to stay
    quiet. Their roadmap for it is in `requests/`.
- **Its design is written but not approved, and nothing is built.**
  - The design is
    [`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`](../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md).
    Two research notes beside it give the exact model and dataset URLs, sizes, input specs and Pi 5
    facts.
  - **Answers the user gave:** no Pi for a while, no second labelled test set for now, IRO works
    within about 2 m.
  - The user has not yet approved it.
  - **Next:** hand the design to the user, who may change it. Once they approve it, write the
    implementation plan (`superpowers:writing-plans`), then build on `iro-vision-bench`.
- **Reviews of the design:**
  - `/codex:adversarial-review` approved it, with no material findings.
  - `/codex:review` was blocked by the second laptop's policy.
  - A builder-check agent's questions were answered and written into the design.
- **Code changed on the second laptop:** commit 405c2c9 on `iro-autonomy-handoff`, also in this
  branch. Six new tests, 89 in all.
  - **A racy bridge test:** it now waits for the count it checks.
  - **Relative paths in iro's config:** `backend.pi_dir`, `decider.edgewatch_dir`, `decider.log` and
    `bridge.secret_file` are now read from where iro starts, before the pi backend moves into `~/pi`.
  - **`decider.model_dir` and `decider.python`:** relative values are now relative to
    `decider.edgewatch_dir`, and a bare interpreter name (`python3`) is looked up on PATH.
- **Checked on the second laptop:** the full setup, both test suites, `laya check`, `iro doctor` and
  `laya-bench`. The numbers are under "Measured on the second laptop".

## Known issues, not fixed yet

Claude's `/code-review` found these on 2026-11-10, next to the code it reviewed. They are outside the
benchmark's scope. Fix them when the user asks, and fix the first one before installing on IRO.

1. **The body service's decider ignores the installer's edgewatch checkout.**
   - `iro-autonomy/scripts/install_pi.sh` finds the edgewatch checkout that `iro-autonomy/` sits in,
     and uses it for the eyes and the Laya install.
   - But `systemd/iro-body.service` passes only `--config iro.toml`, so the decider looks in
     `~/edgewatch`. It then logs "Laya unavailable", or silently uses a stale copy if one exists.
   - **Fix:** render `--set 'decider.edgewatch_dir="@EDGEWATCH@"'` into the unit.
2. **`python -m iro laya-bench --every 0` breaks the replay.** edgewatch skips writing
   `states.jsonl`, so the replay fails. With a reused `--out`, it silently replays the previous run's
   states instead. **Fix:** reject `--every` ≤ 0, and clear old states files before the run.
3. **`LayaProcess.close()` leaks a pipe.** It closes only the worker's stdin, so every LayaProcess
   leaks its stdout pipe (a `ResourceWarning` under `pytest -W default`).
4. **`laya-bench` needs edgewatch installed in `decider.python`.** It runs `python -m edgewatch`
   without `PYTHONPATH`. The default `.venv` has edgewatch installed, so this bites only with a custom
   interpreter.
5. **The installer's OpenCV may be too old for YuNet.** The installer builds edgewatch's venv on
   apt's `python3-opencv`, which is OpenCV 4.6 on Bookworm, and YuNet's 2023mar model may need 4.8 or
   later. Check `cv2.__version__` on the Pi. The design reports this finding but doesn't change the
   installer.

## What this branch is

The user is building **IRO**, a replica of One Kind Artifact's Oka Mushroom Mori companion robot.
- **Hardware:** a Raspberry Pi 5 and two ESP32 boards. BODY drives the Roomba wheels, the head lift
  and the head turn; EYES drives two round screens.
- **Senses:** an Arducam OV9782 USB camera, two INMP441 I2S microphones, and a MAX98357A speaker.
- **Existing software:** the robot's `~/pi` folder (Vaidehi's version), documented in
  [`assets/IRO_Architecture_pi.pdf`](assets/IRO_Architecture_pi.pdf). That code is only on the
  robot, not in any repo here.
- **Today it is teleoperated:** an operator presses keys in `teleop.py`, which plays one of 25
  scenes (page 8 of the PDF: eyes, sound and head/lift moves).

The goal is **autonomy with a manual teleop override**. Scope agreed with the user: IRO stays
**sounds-only**, with no speech and no conversation; its cute sounds are packaged in `~/pi`.

`iro-vision-bench` is `iro-autonomy-handoff` plus the vision-benchmark design and the second laptop's
handoff. `iro-autonomy-handoff` is `local-cpu-emotion-fer` plus the IRO work. Together they add:

| Path | What |
|---|---|
| `iro-autonomy/` | The robot-side repo, previously separate (never committed on its own). The body service, reflexes, arbiter, the Laya decider, voice direction, ZeroClaw bridge and MCP tools, teleop client, Pi installer, systemd units. 89 tests. |
| `src/edgewatch/emotion/bench.py`, `cli.py` | `emotion bench --states [SECONDS]`: saves each config's `/state` every 0.2 s of clip time, which `python -m iro laya-bench` replays. Test in `tests/test_emotion_fer.py`; documented in `docs/EMOTION_FER.md`. |
| `docs/superpowers/specs/` | The vision-benchmark design (awaiting the user's approval) and the two research notes behind it. |
| `handoff/` | This file, the assets that were only on the first laptop, the benchmark reports from both laptops, the user's requests (`requests/`), small tools and the research scripts (`tools/`), the Codex review record, and copies of the Claude memory notes. |
| `handoff/iro-architecture.excalidraw` | The drawing: which model runs where, and every measured performance and latency number with its conditions (first laptop, 2026-11-09). Open it at excalidraw.com (File > Open) or with the VS Code Excalidraw extension. Regenerate it with `python handoff/tools/make_architecture_drawing.py handoff/iro-architecture.excalidraw`. |
| `handoff/iro-architecture.png` | The user's edited version of that drawing (photo of the robot, logos, doodles), exported as PNG. Its edits are not in the `.excalidraw` file. |
| `prompt.txt` | The kickstart prompt for the next Claude Code session. |

## The architecture that was built (the user chose it)

```
camera ─► edgewatch emotion profile (owns the camera, :8765)
            FER-Plus (configs/emotion_fer.yaml) or deepface (configs/emotion.yaml)
                 │ GET /state 10x/s
                 ▼
          iro body service (127.0.0.1:8770; the only owner of the boards)
            reflexes (<0.2 s): track the face, turn toward a voice, ack speech
            decider (Laya, ~1-2 s on the laptop): which scene, from a short menu
            arbiter: stop > teleop > agent > decider > reflex
            bridge ─► ZeroClaw agent on a local Ollama model (optional, 20-45 s per turn, estimated)
                 ▼
          ~/pi Director (25 scenes), Eyes, Head, Wheels ─► BODY / EYES ESP32
operator ─► python -m iro teleop: always wins
```

### How the design got here (decisions, with the reasons)

1. **`saras_ai_robot_v2`** (a Claude Code + MCP robot-car starter) was judged incompatible with
   IRO's serial protocol as it stands.
2. The user chose **ZeroClaw** (zeroclaw-labs, commit a0c90482e) with a local model, in place of
   Claude Code + MCP, and **edgewatch's emotion profile** as the eyes.
3. **Split agreed:** edgewatch owns the camera, one body service owns the boards, and the agent
   acts through MCP tools. Teleop always wins.
4. **Latency:** the LLM path is too slow to react with: estimated 20-45 s per turn on the Pi's CPU,
   never measured. So reflexes handle the instant part, and the user leaned toward **Laya** for
   fast decisions, with ZeroClaw off the reaction path.
5. **Honcho** (memory and learning service) and **Reachy Mini** (Pollen Robotics) were reviewed.
   From Reachy Mini came the voice-direction idea, implemented as `doa.py`. Honcho was not
   adopted: it needs Postgres and an LLM, which is too heavy and slow for the reaction path.
6. **Laya over all 25 scenes, tested zero-shot** (`tools/laya_scene_probe*.py`, 8 hand-written
   situations): 6 of 8 acceptable answers. It matched the emotion word to the scene of the same
   name (a sad face got `sad`, an angry face got `annoyed`) and ignored an instruction not to
   mirror. With 11+ options its fitted temperature (0.10) makes every answer read 100% confident.
   With 5-option menus it got 7 of 8, and its confidence varied. Laya's input budget is 192
   tokens for the question and options, so 25 described scenes get truncated.
7. **The decider therefore picks from short per-situation menus** (3-5 scenes plus "nothing";
   all expressive scenes reachable). `sleep`, `wake`, `ack`, `tired_mind` and `answer` are never
   offered. There is a `never` rule (no annoyed, huff or laughing at a sad, angry or scared face)
   and a stale check (drop the answer if the face left or changed, or after 6 s).
8. **Both emotion models stay, with a switch.** The user observed that deepface gives the better
   spread of emotion scores, while FER-Plus is lighter and more edge-efficient. The robot uses
   `IRO_EMOTION_CONFIG` (installer: `IRO_EMOTION=fer|deepface`, default fer). The benchmark is
   `python -m iro laya-bench --emotion deepface|fer|both`.
9. **On a real clip, Laya's "confidence" (1 - normalized entropy) gated almost everything.** So the
   gate became the top probability (at least 45%). When Laya is unsure or fails, IRO plays the
   reflex table's scene (sad → comfort, an arrival → hello), so it never does worse than the table.
10. **Teleop scenes are logged** with what IRO saw (`~/.local/share/iro/decisions.jsonl`). That
    is the training data for fine-tuning Laya to choose from the full set the way the operator
    does. Fine-tuning needs PyTorch, which the first laptop couldn't load (the second one could).
11. **(2026-11-10) Vision models get measured before the milestone.** The user's pasted comparison
    of FER models quoted accuracies above anything published. So the design measures every
    candidate the same way: detector + classifier, memory, latency and accuracy, laptop first and
    the Pi later with the same command. See the design doc.

## Measured on the first laptop (conditions matter)

Surface Laptop 3 (i7-1065G7, 4 cores), **on battery, at about 49% charge**, Windows 11, Python
3.14. Reports: [`bench/`](bench/).

**The emotion models on the 29-second face test video** (`assets/faces_test.mp4`, made from
edgewatch's 20 test photos, 1280×720, 15 fps), every frame processed:

| | deepface (YuNet) | FER-Plus (MediaPipe) |
|---|---|---|
| Detector, ms per frame (p50) | 42.7 | 10.3 |
| Emotion model, ms per frame | 9.8 | 5.8 |
| Frames per second | 11.5 | 21.0 |
| Top probability / spread (entropy 0..1) of the closest face | 0.71 / 0.36 | 0.86 / 0.20 |
| Seconds by emotion | happy 12, angry 7, sad 5, neutral 4 | neutral 16, happy 11 |

**Laya (int8, 2 threads) choosing scenes on those states.** This is the table from
[`bench/laya-bench-first-run/report.md`](bench/laya-bench-first-run/report.md), with the later gate
(top probability at least 45%, table fallback):

- **Arrivals:** happy at 69%/56% (deepface input) and 61%/55% (FER input), so Laya decided.
- **Sad face:** comfort 37%, so unsure, and the table's comfort plays.
- **Angry face:** nothing 34% against comfort 32%, so unsure, and the table's comfort plays.
- **Calm watcher (FER only):** listen 26%, so unsure, and nothing plays.
- **Speed:**
  - 1.1-1.7 s per decision when the CPU was free;
  - up to 6 s when it was busy;
  - `iro doctor` measured 1.1-1.2 s.
- **Stale drops:** the clip changes expression every ~5 s, so some answers came after the face had
  changed and were dropped. How many depends on Laya's delay:
  - CPU busy, Laya ~6 s: 3 of 4 deepface answers dropped;
  - Laya 1.2-1.4 s times 2.5 (about 3 s, a guess at the Pi): 2 of 4 dropped.

  (Corrected 2026-11-09: an earlier version said almost all were dropped at 2.5 times. That came
  from a replay bug, since fixed, which applied the clip's last answers 60 s late.) The drawing
  `iro-architecture.excalidraw` charts these delays.
- **Scale:** no labels, one clip, photos rather than IRO's camera. These numbers show how the two
  models differ, not which is more accurate.

## Measured on the second laptop (2026-11-10 and 11)

The same model as the first laptop: Surface Laptop 3, Windows 11, Python 3.14.10. Reports and
conditions: [`bench/second-laptop-2026-11-10/`](bench/second-laptop-2026-11-10/README.md).

- **Setup checks, 2026-11-10.** On battery at 92% falling to 40%, Balanced power plan, with Chrome
  keeping 40-70% of the CPU busy.
  - `laya check --model laya-en-fp32 --limit 3`: **PASS** (12 of 12 rows equal to the official
    laya 0.3.4).
  - `iro doctor`: Laya int8 with 2 threads took 1.17-1.40 s per decision.
  - `emotion bench` on the face test video: deepface 11.5 fps, FER-Plus 22.4 fps (first laptop: 11.5
    and 21.0).
  - `laya-bench`: Laya p50 1244 ms (deepface states) and 1305 ms (FER states).
  - Laya gave the same answers as on the first laptop, with the same probabilities.
- **Tests, 2026-11-11 at 00:55.** On AC power at 86%, CPU 13% busy:
  - edgewatch: **88 passed, 3 skipped** in 125 s. The skipped ones need the optional face-structure
    models (mtcnn, haar, mediapipe), which are not installed.
  - iro-autonomy: **89 passed** in 15.5 s.
- **What that laptop could and couldn't run:**
  - **Blocked:** the same application control as the first laptop blocked unsigned `.exe` files:
    llama.cpp's server, the venv launchers, and Git Bash's `sort` and `timeout`.
  - **Worked:** VC++ 14.50 is installed, so **PyTorch 2.15 CPU imports and trains** there. The first
    laptop's old runtime blocked it.
  - **Codex:** `/codex:review` was blocked, while `/codex:adversarial-review` ran.

## Not verified anywhere yet

- **Anything on IRO itself.** `iro-autonomy/src/iro/backend/pi.py` was written from the PDF, not
  from the `~/pi` code. On the robot, run `python -m iro doctor` first: it prints the real
  signatures, and any fixes go in that one file.
- **ZeroClaw at runtime.** The first laptop blocked unsigned `.exe` files, so only its config schema
  and docs were used. Run `zeroclaw --config-dir ~/.config/iro/zeroclaw doctor` on the Pi.
- **Speed on the Pi 5:** Laya's speed, edgewatch at 640×480, the vision benchmark's candidates, and
  the Ollama model's turn time.
- **MediaPipe on the Pi:** an aarch64 wheel exists (mediapipe 1.2.2, checked 2026-11-10), but it has
  not been imported on a Pi. If it fails, use `IRO_EMOTION=deepface`, or FER-Plus with
  `--set emotion.detector=yunet`.
- **Voice direction on the real mics:** mic spacing, `head_deg_per_s`, echo, motor noise, and
  sharing the mics with the `~/pi` Listener.
- **Tuning:** the tracking gains, the decider's menus and its 45% threshold are first guesses.
- **The user's own webcam:** never switched on. Ask before doing it.

## Setting up the new machine

```bash
git clone https://github.com/PrithiveenKumaarRamkumar/edgewatch.git && cd edgewatch
git checkout iro-vision-bench
python -m venv .venv                      # Python 3.11+; both laptops used 3.14
.venv/bin/python -m pip install -e ".[cv,dev,local]"      # Windows: .venv\Scripts\python
# FER-Plus: MediaPipe without its opencv-contrib dependency (docs/EMOTION_FER.md)
.venv/bin/python -m pip install --no-deps mediapipe==1.2.2 && .venv/bin/python -m pip install absl-py flatbuffers matplotlib sounddevice
# the models are git-ignored; download / rebuild them
.venv/bin/python -m edgewatch --config configs/emotion.yaml emotion install          # YuNet, deepface's model, Haar
.venv/bin/python -m edgewatch --config configs/emotion_fer.yaml emotion install      # BlazeFace and the others
mkdir -p models/emotion && cp handoff/assets/ferplus_pd.onnx models/emotion/          # the converted FER-Plus model
.venv/bin/python -m edgewatch --config configs/local.yaml laya install                # Laya: 0.85 GB download, ~3.5 GB free needed
.venv/bin/python -m pytest -q                                                         # edgewatch tests
.venv/bin/python -m edgewatch --config configs/local.yaml laya check --model laya-en-fp32 --limit 3   # must print PASS

cd iro-autonomy
python -m venv .venv && .venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest                                                            # 89 tests
.venv/bin/python -m iro --backend sim --set 'decider.edgewatch_dir=".."' doctor       # times one Laya decision
.venv/bin/python -m iro --set 'decider.edgewatch_dir=".."' laya-bench --video ../handoff/assets/faces_test.mp4
cd ..

# the vision benchmark trains and ports models with PyTorch, in a venv of its own (.venv-* is git-ignored)
python -m venv .venv-torch && .venv-torch/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

- **Versions that worked on the second laptop** (Windows, Python 3.14.10):
  - **edgewatch's `.venv`:** onnxruntime 1.31.1, opencv-python-headless 5.0.0.93, mediapipe 1.2.2
    (`--no-deps`) with protobuf 7.36.2, numpy 2.5.4, onnx 1.23.2, tokenizers 0.23.3,
    huggingface_hub 2.4.0;
  - **iro-autonomy's `.venv`:** numpy 2.5.4, pytest 9.2.0;
  - **`.venv-torch`:** torch 2.15.0+cpu and nothing else yet.
  - **Still to add to `.venv-torch`:** the plan adds torchvision, timm, h5py and onnx as it needs
    them. The FER research note says torchvision 0.29.2 requires torch 2.14 or later, but it hasn't
    been tried with 2.15.
- **The fall pipeline** (`HANDOFF.md`) also needs `VisionLearning_Project.mp4` in `~/Downloads/`. It
  is in `handoff/assets/`. Then run `edgewatch demo-set`, and the YOLO and VLM downloads listed
  there.
- **Paths:**
  - `decider.edgewatch_dir` defaults to `~/edgewatch`.
  - Relative paths in iro's config are read from where iro starts (since 405c2c9). So `".."` from
    `iro-autonomy/` works for `doctor`, `laya-bench` and the body service.
  - On the Pi, the installer finds the edgewatch checkout that `iro-autonomy/` sits in. That covers
    the eyes and the Laya install, but not yet the body's decider (Known issues, 1).
- **Windows-only restrictions:** `winrt.py`'s `msvcp140.dll` preload, and the advice to run
  everything as `python -m`, came from the laptops' restrictions, which both laptops had. Check
  whether the new machine has them; on Linux or macOS they don't apply.

## What was on the laptops, and where it is now

**The first laptop (until 2026-11-09):**

| On the first laptop | Now |
|---|---|
| `~/iro-autonomy` (separate folder, `git init`, never committed) | `iro-autonomy/` in this branch |
| edgewatch's uncommitted `--states` change | committed in this branch |
| `~/Downloads/IRO_Architecture_pi 1.pdf` | `handoff/assets/IRO_Architecture_pi.pdf` |
| `~/Downloads/VisionLearning_Project.mp4` (the team's eldercare demo) | `handoff/assets/VisionLearning_Project.mp4` |
| `models/emotion/ferplus_pd.onnx` (converted once with TensorFlow 2.19 in a separate Python 3.12 venv) | `handoff/assets/ferplus_pd.onnx`; to rebuild it: `scripts/convert_fer_model.py` from [vicksam/fer-model](https://github.com/vicksam/fer-model) |
| the 29-second face test video (scratchpad) | `handoff/assets/faces_test.mp4` |
| the rest of `models/` (4.8 GB: Laya, VLMs, YOLO, emotion models) | not in git (too large); the setup commands above download them |
| `data/demo` (clips and frames) | rebuild: `python -m edgewatch demo-set` from the demo video |
| `~/custom-emotion-model/fer-model` (the user's checkout) | public: github.com/vicksam/fer-model |
| `~/zeroclaw/zeroclaw` (clone at a0c90482e) | public: github.com/zeroclaw-labs/zeroclaw |
| `~/honcho/honcho`, `~/pollen_robotics/reachy_mini`, `~/saras/saras_ai_robot_v2`, `~/facial_reaction/...` | reviewed only; nothing from them is needed |
| scratchpad probe scripts, the stand-in ZeroClaw webhook, the benchmark reports | `handoff/tools/`, `handoff/bench/` |
| Claude Code memory notes | `handoff/memory/` (read them; recreate any that still apply in the new session's memory) |

**The second laptop (2026-11-10 and 11):**

| On the second laptop | Now |
|---|---|
| Claude Code memory notes | `handoff/memory/`, updated: `MEMORY.md` is the index, and `second-laptop.md` describes that machine |
| the user's requests and answers (chat only) | `handoff/requests/2026-11-10-vision-benchmark-and-roadmap.md`, word for word |
| the research agents' reports (chat only) | `docs/superpowers/specs/2026-11-10-iro-vision-benchmark-research-fer.md` and `-research-pi5.md` |
| the research scripts (scratchpad) | `handoff/tools/research/` (all but `ob_perf.py`; see its README) |
| the `laya-bench` runs and the `laya check` output | `handoff/bench/second-laptop-2026-11-10/` |
| `.venv-torch` (torch 2.15.0+cpu, 0.7 GB) | not in git; the setup above rebuilds it |
| partial downloads made during the research (FER+ labels, Mini-Xception weights, papers, the first bytes of wheels and models) | not kept; the research notes give each URL and size |
| `~/Downloads/IRO_Architecture_pi 1.pdf` | byte-identical to `handoff/assets/IRO_Architecture_pi.pdf` |

**Tools:**
- `tools/laya_scene_probe.py`: the 25-scene vs 5-scene probe. Run it with edgewatch's Python:
  `python handoff/tools/laya_scene_probe.py <edgewatch dir> models/laya/en int8`. The `_steer`
  variant adds the "don't mirror" instruction.
- `tools/fake_zeroclaw.py`: a stand-in for ZeroClaw's webhook channel on 127.0.0.1:8771. It checks
  the HMAC signature, prints each observation, and replies to the body service's `/agent/reply` on
  :8770. Usage: `python handoff/tools/fake_zeroclaw.py <secret>`, with the same secret in
  `IRO_WEBHOOK_SECRET` for `python -m iro body`.
- `tools/research/`: the checks behind the research notes (wheels for the Pi, its 16 KB pages, FER+
  row alignment, ONNX inputs). See its README.

## Next steps, most useful first

1. **On the new machine:** run the setup above.
   - Both test suites must pass, `laya check` must print PASS, and `iro doctor` must time Laya.
   - Record the machine's speed next to the two laptops'.
2. **The vision benchmark (the user's open request):**
   - Hand the design to the user, then get it approved, or changed and approved.
   - Write the plan (`superpowers:writing-plans`), then build it on `iro-vision-bench`.
   - Run it on the new machine, on AC power.
   - Write the recommendation. A fresh reviewer agent and `/codex:adversarial-review` challenge it,
     then it goes to the user.
   - The Pi run comes later, from the runbook the design asks for (`docs/VISION_BENCH.md`).
3. **The milestone branch:** after the benchmark, the user creates a branch for the stationary
   companion (their roadmap is in `requests/`). Much of its steps 1, 3 and 4 already exists in
   `iro-autonomy/`, unverified on the robot; its safety step (2) and mobility step (6) do not.
4. **The known issues** above, when the user asks; the first one before installing on IRO.
5. **Record a labelled clip:** the user acts emotions on purpose in front of a webcam, noting when.
   Use `python -m edgewatch emotion record --source 0 --seconds 60`, then `iro laya-bench`. Ask
   before turning on any camera. This replaces the photo video, and adds labels to score both
   emotion models and Laya. A clip like it, from IRO's own camera, would also be the colour test set
   the vision benchmark lacks.
6. **On IRO:**
   - install, run `iro doctor`, and fix `backend/pi.py` against the real `~/pi` signatures;
   - calibrate tracking signs, voice direction and `head_deg_per_s`;
   - measure Laya on the Pi 5.
7. **Collect operator data:** run teleop sessions with the decider logging, then fine-tune Laya on
   the operator's choices where PyTorch works (it did on the second laptop). That is the path to
   Laya choosing from all 25 scenes, which the user asked about.
8. **Offered, not started:**
   - move face tracking into the body service;
   - an idle "alive" layer (glances and small sounds while nobody interacts);
   - SFace face identity, so IRO knows people;
   - an outcome log with a contextual bandit;
   - phase 4 safety sensors (wheel-drop, front ToF) before ever allowing the agent to drive.

## How the user wants to work

These held on both laptops (confirmed again on 2026-11-10). Confirm with the user that they still
hold.

- Commit or push only when asked. Each new direction gets a new branch.
- Measure before claiming, and write the conditions next to the numbers.
- Don't switch on the user's webcam or microphone without asking.
- Safety defaults stay on unless the user asks:
  - `arbiter.allow_agent_drive = false` until IRO has safety sensors;
  - stop is always allowed;
  - teleop always wins.
- The control API stays on 127.0.0.1.
- Secrets never go in git. The webhook secret lives in `~/.config/iro/webhook_secret`, written by
  the installer.
- The repo stays private: `handoff/assets/` holds unlicensed weights and footage of people.
- Python, YAML, shell and TOML files use LF line endings.
- Never work around security policies. Stop only processes you started.
- Ask before any single download over 2 GB, or when disk or network looks tight.
- Wait for a go-ahead before long benchmarks or big changes.
- When a session ends, hand off through the repo, as this file does (asked on 2026-11-11). The next
  session may be on another machine, with no memory of this one.
