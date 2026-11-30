# IRO autonomy

IRO decides for itself how to react: fast reflexes handle tracking and the first reaction, Laya (a
small decision model) picks which of IRO's scenes to play, an optional local LLM agent handles the
rest, and a teleop operator can take over at any moment. It builds on IRO's
existing software ("IRO Software Architecture", the `~/pi` folder, Vaidehi's version). The firmware,
device drivers, Director and its 25 scenes stay as they are and become the output half, as the
document's roadmap (section 8) proposes.

```
 USB camera ─► edgewatch emotion profile ──GET /state, 10×/s──►┐
               (iro-perception, :8765, owns the camera;        │
                FER-Plus or deepface: IRO_EMOTION_CONFIG)      │
 2 mics ─────► ~/pi Listener (Vosk) + emotion_bank ───────────►│   BODY SERVICE (iro-body, 127.0.0.1:8770)
                                                               │   the one owner of the boards, mic, speaker
 operator ───► python -m iro teleop ──────────────────────────►│   ├ reflexes: track face, mirror emotion,
               (any key takes control; p hands it back)        │   │   greet, ack speech    (no model, <0.2 s)
                                                               │   ├ decider: Laya picks the scene from a
                                                               │   │   short menu (edgewatch's venv, ~1-2 s)
                                                               │   ├ arbiter: stop > teleop > agent > decider > reflex
 ZeroClaw agent ◄── signed webhook :8771 "what IRO noticed" ───┤   └ bridge: what is worth the agent's time
 (iro-agent, local model on Ollama :11434)                     │
       └──── MCP tools iro__* (stdio) ──► control API ────────►┘
                                                               ▼
                                   ~/pi Director (25 scenes), Eyes, Head, Wheels, SoundPlayer
                                                               ▼
                                              BODY ESP32 (wheels, lift, head)   EYES ESP32 (2 screens)
```

## Who decides what

| Layer | How fast | What it decides |
|---|---|---|
| **Reflexes** (`reflex.py`) | one camera poll, under 0.2 s | eyes and head follow the closest face; a feeling scene or a blink-and-boop for heard speech; a wake phrase wakes IRO; a voice from the side while nobody is in view turns the eyes and head toward it, using both head mics (off until calibrated). Without the decider they also mirror a settled emotion (happy → happy, sad/fear/angry → comfort, surprise → ooh, disgust/contempt → huh) and greet arrivals |
| **Decider** (`decider.py`, Laya) | about 1-2 s on the laptop; Pi not measured | which scene to play when someone arrives, holds an emotion, watches quietly, leaves, or nobody has come for 10 minutes: one of 3-5 scenes from page 8 of the architecture document, or nothing. When Laya is unsure or fails, the reflex table's scene |
| **Agent** (ZeroClaw + local model) | seconds per turn | what reflexes can't: comforting someone who stays sad (edgewatch's 10 s check-in), answering what was said, celebrating, sleeping when nobody is around and waking on a greeting, switching reflexes off when they misfire |
| **Teleop** (`python -m iro teleop`) | instant | anything. The operator overrides both until they hand control back, or 30 s after their last key |

### The arbiter (`body.py`)

Every action from any source goes through `Body.request()`:

- `stop` is always allowed, from anyone.
- **Teleop** takes control with its first key and stops the wheels. Agent and reflexes are refused
  until 30 s after the operator's last key (`arbiter.teleop_hold_s`) or until they press `p`.
  `l` locks control with no timeout.
- **The agent** gets a lease after each scene: for the scene's length plus 8 s, reflexes don't
  overwrite its expression. When the agent points the eyes or head, face tracking pauses. It
  cannot drive while `arbiter.allow_agent_drive = false` (the default).
- **The decider** only plays scenes. It is refused while teleop is in control, during the agent's
  lease and while IRO sleeps; while its scene plays, reflexes leave IRO's expression alone.
- **Reflexes** wait for scenes that move the head and do nothing while IRO sleeps, except wake.

### The decider (`decider.py`)

Laya answers a typed "choice" question in one forward pass of a ModernBERT encoder. It is run by
edgewatch's ONNX code in edgewatch's venv (`laya_worker.py`, over pipes), so the body service stays
standard-library only. A probe on 2026-11-08 showed that, zero-shot, it is a poor 25-way chooser:
it matched the emotion word to the scene of the same name (an angry face got `annoyed`), ignored
instructions, and read every answer as 100% confident. So the decider narrows the choice:

- **Situations:** someone arrived, the closest face holding an emotion for 1 s (each emotion is its
  own situation), a calm face watching for 15 s, someone leaving after a visit of 30 s or more,
  nobody for 10 minutes. Each fires once per face; emotions may fire again after 60 s.
- **Menus** (`[decider.menus]`): 3-5 of page 8's scenes per situation, plus `nothing`. Together they
  reach every expressive scene. `sleep`, `wake` (held states the body manages), `ack`, `tired_mind`
  (the companion's) and `answer` (IRO doesn't talk) are never offered.
- **What Laya reads:** a few sentences built from edgewatch's state. They include the emotion
  model's whole reading ("Emotion scores: sad 51%, neutral 19%, fear 15%"), not just its top word,
  and never the model's name, since a name alone moved Laya's answers on edgewatch's footage.
- **Unsure:** if Laya's top answer is under 45% (`min_probability`), IRO plays what the reflex table
  would (sad → comfort, an arrival → hello), or nothing with `unsure = "nothing"`. The same happens
  if Laya fails.
- **Never** (`[decider.never]`): no `annoyed`, `huff`, `no` or laughing at a sad, angry or scared
  face, whatever the menu or Laya says.
- **Stale:** an answer is dropped if that face has left, its emotion changed, or more than 6 s
  passed.
- **Log** (`decider.log`, `~/.local/share/iro/decisions.jsonl`): every decision, and every scene the
  operator picks in teleop next to what IRO saw. The operator's rows are the training data for
  fine-tuning Laya to choose the way the operator does; zero-shot it can't.

If Laya can't start, or `decider.enabled = false`, the reflexes greet and mirror as before.

### Choosing the emotion model: `python -m iro laya-bench`

edgewatch's branch `iro-companion` has IRO's two eye profiles: `configs/iro_fer.yaml` (YuNet +
FER-Plus, 8 emotions, the default and the lighter one) and `configs/iro_deepface.yaml` (YuNet +
deepface's FER-2013 model, 7 emotions). The robot runs the one named by `IRO_EMOTION_CONFIG` in
`~/.config/iro/iro.env`; the installer writes it from `IRO_EMOTION=fer|deepface` (default fer), and a
rerun keeps the profile that file already names.

The benchmark compares them as inputs to Laya, on identical frames:

```powershell
python -m edgewatch emotion record --source 0 --seconds 60 --out data/emotion/me.mp4   # in edgewatch, once
python -m iro laya-bench --video C:\path\to\me.mp4                  # --emotion deepface|fer|both (default both)
python -m iro laya-bench --states deepface=...\emotion\states.jsonl --states fer=...\emotion_fer\states.jsonl
python -m iro laya-bench --video me.mp4 --latency-scale 2.5          # Laya's time x 2.5, for a slower CPU
```

It works in three steps:
1. edgewatch plays the clip through each model, saving its `/state` every 0.2 s
   (`emotion bench --states`).
2. Each saved state is replayed on the clip's clock through the code IRO runs: `Perception`, then
   the decider with real Laya, then the arbiter with the sim backend. Laya's measured time passes
   on the clip's clock before its answer is acted on, so the stale check sees what IRO would.
3. `report.md` compares the models:
   - the spread of their emotion scores (mean top probability and entropy);
   - the situations each produced;
   - Laya's top three answers;
   - what was played (by Laya or by the table), waited or dropped, and why;
   - Laya's time.

**First run** (2026-11-08, this laptop on battery, the 29-second test video made from edgewatch's
test photos, Laya int8 with 2 threads):

| | deepface | FER-Plus |
|---|---|---|
| Mean top probability / entropy of the closest face's scores | 0.71 / 0.36 | 0.86 / 0.20 |
| Situations | arrived 2, sad 1, angry 1 | arrived 2, watching 1 (it read the sad photo as neutral) |
| Laya's arrivals | happy 69% and 56% | happy 61% and 55% |
| Laya on the sad / angry face | comfort 37% / nothing 34%: unsure, so the table's comfort | (no such situation) |
| Laya on the watching face | (no such situation) | listen 26%: unsure, nothing |

- **Speed:** Laya took 1.1-1.7 s per decision when the CPU was free, and up to 6 s when it was
  busy (on battery).
- **Stale drops:** this clip changes expression every 5 s, so slow answers often arrived after the
  face had changed. With the CPU busy (Laya about 6 s), 3 of 4 deepface answers were dropped. At
  Laya's free-CPU time times 2.5 (about 3 s), 2 of 4 were dropped. Real faces usually hold longer.
- **Spread:** deepface spreads its scores more, which gives Laya more to read. FER-Plus is lighter
  and surer.
- **Not accuracy:** both were measured on photos, not on IRO's camera, and without labels. Act the
  emotions on purpose and note when, to score them.

### What the agent is told (`bridge.py`)

The bridge sends only these, signed with HMAC as ZeroClaw's webhook channel requires:
- heard sentences;
- check-ins;
- an emotion that the closest face has held for 3 s;
- arrivals, departures, and 10 quiet minutes.

**One turn at a time.** News that arrives while the model is still thinking is merged into the next
message. That message goes out when the agent's reply comes back, or after 120 s. Nothing goes to
the agent while teleop is in control.

### What the agent can do (`mcp_server.py`, tools `iro__*`)

`get_world_state`, `play_scene` (23 scenes, level 1-3), `show_expression`, `look` (eyes, or the
head too), `set_head_height`, `set_sleep`, `set_reflexes`, `drive` (refused unless allowed), `stop`,
and `ask_camera` (edgewatch's VLM, if one is configured). The agent's persona and rules are in
`zeroclaw/workspace/`: IDENTITY, SOUL, AGENTS, TOOLS and USER.md. Its risk profile allows only
these tools plus memory: no shell, no files, no web.

## Try it on a laptop (no robot)

The `sim` backend prints what IRO would do. Everything is standard-library Python 3.11+.

```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -e ".[test]"
.venv\Scripts\python -m pytest                                                # 126 tests (2026-11-27), no hardware

# terminal 1: the body service, printing instead of moving
.venv\Scripts\python -m iro --backend sim --set bridge.enabled=false body
# terminal 2 (edgewatch checkout, branch iro-companion): the eyes, on the webcam
.venv\Scripts\python -m edgewatch --config configs/emotion_fer.yaml emotion run --source 0   # or emotion.yaml (deepface)
# terminal 3
.venv\Scripts\python -m iro say "I had such a bad day"      # speech without a microphone
.venv\Scripts\python -m iro state                           # what IRO knows (what the agent reads)
.venv\Scripts\python -m iro cmd scene name=comfort level=2  # one command, as the agent
.venv\Scripts\python -m iro teleop                          # the keyboard; p hands control back
```

With Laya installed in edgewatch (`python -m edgewatch --config configs/local.yaml laya install`), add
`--set 'decider.edgewatch_dir="C:/Users/you/edgewatch"'` to the body service to run the decider.

## Install on IRO (Raspberry Pi 5)

**What it expects:**
- `~/pi_prithiveen`, the development copy of `~/pi`, with the robot code in it;
- `~/pi_prithiveen/edgewatch`, the edgewatch checkout on branch `iro-companion`, with this folder inside it at
  `~/pi_prithiveen/edgewatch/iro-autonomy` (both emotion models);
- only with `IRO_AGENT=1`: ZeroClaw (its `install.sh`, or `cargo build --release` from your clone at
  `~/zeroclaw/zeroclaw`) and [Ollama](https://ollama.com/download/linux).

8 GB of RAM is advisable: Laya int8 takes about 0.8 GB, and a 3B agent model about 2.5 GB, next to
edgewatch and Vosk. With the decider choosing scenes, the agent is optional.

```bash
cd ~/pi_prithiveen/edgewatch/iro-autonomy && ./scripts/install_pi.sh
```

**The defaults:**
- `PI_DIR=~/pi_prithiveen`
- `ROBOT_VENV=$PI_DIR/.venv`
- `EDGEWATCH`: the checkout the script sits in, else `$PI_DIR/edgewatch`
- `IRO_EMOTION=fer` (`deepface` for the other model) and `IRO_MODEL=qwen2.5:3b` (the agent's model)

**Opt-ins**, all off unless set to `1`:
- `IRO_MICS=1`: the body unit opens IRO's microphones (`--set speech.enabled=true`). Without it,
  `iro.toml` has `speech.enabled = false`.
- `IRO_AGENT=1`: sets up ZeroClaw and Ollama (steps 5 and 6), installs `iro-agent.service`, and leaves
  `--no-agent` off the body unit. Without it each step prints one line saying it was skipped.
- `IRO_LAYA_INSTALL=1`: runs `laya install` (about 2.4 GB of downloads and files, minutes of full load).

**Rules it keeps:**
- It never runs `sudo`. If `python3 -m venv` fails, it stops and prints `sudo apt install python3-venv` for
  you to run.
- It refuses `PI_DIR`, `ROBOT_VENV`, `EDGEWATCH`, `IRO_WORKSPACE` or the folder it runs from when any of them is
  `~/pi`, `~/pi2`, `~/robot-venv` or `~/esptool-venv`, or inside one (also through a link). It does this before
  it changes anything. A leading `~` is expanded as the body service does, and a relative path is refused.
  Paths are compared by folder, so `~/pi_prithiveen` passes. There is no override.
- It runs `bin/python -m pip` (never `bin/pip`) and checks that each venv's python belongs to that venv, so a
  venv copied from `~/robot-venv` cannot install into the original.
- It only reads `~/robot-venv` (`pip freeze`, with no `.pyc` files written) and writes nothing there.

**What it sets up** (it never overwrites an existing secret or config, and starts nothing):
- creates `~/pi_prithiveen/.venv` with `--system-site-packages`, like `~/robot-venv`; installs the packages
  `~/robot-venv` added itself, then `iro`;
- refuses an `iro.env` that still names a laptop profile (`configs/emotion_fer.yaml`, `configs/emotion.yaml`)
  or anything but the two IRO profiles, and prints the line to use instead, before it changes anything;
- sets up edgewatch's venv, without system packages, with the OpenCV (`opencv-python-headless==5.0.0.93`),
  ONNX Runtime (`1.31.1`) and NumPy (`2.5.4`) versions measured on IRO, no MediaPipe and no apt OpenCV;
- stops when a face model (YuNet, and FER-Plus or deepface's) is missing or is a Git LFS pointer; copy
  `models/emotion/ferplus_pd.onnx` from the laptop, since converting it needs TensorFlow. A missing
  `models/yolo/yolov8n_320.onnx` only warns. Then `emotion verify` loads both face models once;
- checks Laya's four files in `models/laya/en` (`model_int8.onnx`, `tokenizer.json`, `tokenizer_config.json`,
  `rl_agent_config.json`). Copy them from the laptop. If any is missing, empty or a Git LFS pointer, it warns
  and the decider stays off, so the reflex table picks scenes
  (`handoff/iro-bringup-runbook.md`);
- writes a random webhook secret to `~/.config/iro/webhook_secret`;
- picks the camera from `/dev/v4l/by-id` and records the emotion model, both in `~/.config/iro/iro.env`;
- with `IRO_AGENT=1`: renders `configs/zeroclaw.toml` into `~/.config/iro/zeroclaw/config.toml`, a config dir
  of its own, so an existing `~/.zeroclaw` is untouched; links the persona files into the agent's workspace;
  pulls the model;
- installs two systemd user units (three with `IRO_AGENT=1`). The body unit passes `backend.pi_dir` and
  `decider.edgewatch_dir`, so a unit never imports `~/pi`.

**To uninstall** (the installer prints this too; nothing else was changed):
1. `systemctl --user stop iro-perception iro-body iro-agent` (also an `iro-agent` from an earlier install)
2. `rm -f ~/.config/systemd/user/iro-perception.service ~/.config/systemd/user/iro-body.service ~/.config/systemd/user/iro-agent.service` (only these three: any other `iro-*` unit is not ours)
3. `systemctl --user daemon-reload`
4. `rm -rf ~/.config/iro ~/.local/share/iro`
5. `rm -rf ~/pi_prithiveen/.venv ~/pi_prithiveen/edgewatch/.venv` (the installer prints only paths inside `PI_DIR`)
6. the checkout, if you don't want it: `rm -rf ~/pi_prithiveen/edgewatch`

**Then:**
1. Stop `teleop.py`, `companion.py` and `camera/live_view.py`. Only one program may own the boards
   and the camera.
2. Start: `systemctl --user start iro-perception iro-body` (add `iro-agent` with `IRO_AGENT=1`)
3. Check: `~/pi_prithiveen/.venv/bin/python -m iro doctor`. Read its "body (backend pi)" section carefully on the
   first run: an "ok" there means the methods exist, so compare each printed signature with `backend/pi.py`'s calls
   (see "Verified, and not yet" below).
4. Calibrate: stand off to one side and watch edgewatch's dashboard (`http://127.0.0.1:8765/` over
   an SSH tunnel).
   - If the eyes look away from you, set `tracking.look_sign = -1` in `configs/iro.toml`.
   - If the head turns away, set `tracking.head_sign = -1`.
   - Restart `iro-body`.
   - **Voice direction** (optional, `[sound_direction]`):
     1. Measure the distance between the two mic holes and set `mic_spacing_m`.
     2. Set up the shared mic device from `configs/asound.conf.example` as `~/.asoundrc`. Otherwise
        keep `speech.enabled = false` (the default), since IRO doesn't converse.
     3. Run `python -m iro hear-where` and speak from IRO's left, then its right. Left should read
        negative; if it doesn't, set `swap_channels = true`.
     4. Time a head turn at the normal speed and set `head_deg_per_s`.
     5. Set `enabled = true` and restart `iro-body`.
5. Drive by hand at any time: `~/pi_prithiveen/.venv/bin/python -m iro teleop`.
   The dashboard, from the laptop: `ssh -N -L 8765:127.0.0.1:8765 iro`. A short run with a report:
   `~/pi_prithiveen/.venv/bin/python -m iro acceptance --seconds 120`.
6. Optional:
   - no LLM agent, only the decider and reflexes: leave out `IRO_AGENT=1` (or `systemctl --user stop iro-agent`);
   - switch the emotion model: edit `IRO_EMOTION_CONFIG` in `~/.config/iro/iro.env`, then
     `systemctl --user restart iro-perception`.
7. At boot: `systemctl --user enable iro-perception iro-body && sudo loginctl enable-linger $USER` (you run the `sudo` yourself)

**Logs:**
- `journalctl --user -fu iro-body`: reflexes, the decider's choices, what was heard, the agent's replies
- `~/.local/share/iro/decisions.jsonl`: every decision and every operator scene
- `journalctl --user -fu iro-agent`
- `iro state --json`: everything at once

### Short timed runs: `python -m iro acceptance`

Run it on the robot after the install. IRO's Pi 5 has no cooler, so the runs are short.

- **Before it starts anything** it reads the temperature. If that can't be read, or is already at the
  limit, it starts nothing, stops nothing (not even units that are already running) and returns 3. It also records the units' state, the clock, the throttle flags
  and `EXT5V_V` (when `vcgencmd` can read it).
- **One run at a time:** while another `iro acceptance` process is alive (it reads `/proc`), it starts nothing, arms
  nothing, stops nothing and returns 3.
- **The run:** it starts `iro-perception` and `iro-body` (`systemctl --user start`, only those not already
  running), waits up to 90 s for edgewatch's `/state`, polls it twice a second and reads the sensors every
  second.
- **Defaults:** a 20 s warm-up that is not scored, then 120 s scored (so 140 s in all). `--seconds`,
  `--warmup`, `--poll-hz` (at least 1, so the guard runs every second), `--units`, `--max-temp`, `--out` and `--note TEXT` (what the tool can't see, such
  as "no cooler, phone charger") change them.
- **Measures:**
  - delivered fps, frame age (p50, p95, max), person-result age. Frame age counts from when edgewatch read the
    frame from the camera, so the processing is in it. A frame that waited in the camera's V4L2 buffer before that
    read is older than it says, and the report notes this;
  - frames lost: `dropped` for a video file, `late` for a live camera. A late frame arrived more than 1.5
    frame periods after the previous one, whether the camera or the processing was slow: read it beside fps
    and capped;
  - capped frames, person calls, polls that saw a person error;
  - each unit's CPU share and peak memory, for the whole unit (its cgroup, so Laya's worker counts), or
    the main process only when the cgroup can't be read, as the report says. The report gives both
    `memory.peak` (it includes page cache) and the sampled peak of the summed VmRSS, each labelled. A unit
    keeps one source for the whole run, and a failed read skips the sample;
  - temperature, ARM clock, the throttle flags new since the start, and when Laya became ready;
  - restarts: a changed pid, a rising restart count or counters going backwards (one restart counts once).
    If no unit numbers could be read, "no restarts" is "not measured".
- **Passes when:**
  - fps is within 10% of `settings.camera_fps` (15);
  - frame age p95 is under 0.2 s;
  - the person result is at most 1.0 s old;
  - no frames were lost;
  - nothing restarted.
  A criterion with no data is "not measured" and counts as not passed.
- **The guard:** at 85 C (checked every second), or when the temperature can't be read three times in a
  row, it stops the units and ends the run. It stops them even with `--no-start`.
- **Every exit stops what the run started:** the normal end, the guard, an error, Ctrl+C, SIGTERM, SIGHUP
  and `/state` going away.
  - A dropped SSH session sends no signal unless it had a terminal (`ssh -t`): sshd hangs up only sessions that
    have one. Over plain `ssh`, the run goes on to its planned end, with the guard on, then stops the units.
  - It also stops units that `iro-body` pulled in (`Wants=`), but leaves units that were already running.
  - Each stop is checked with `is-active` and retried once. If a unit is still running, the report and
    stderr say so and the return code is 3.
  - Signals are ignored while the stops run, and `systemctl stop` runs in its own session.
  - A failed `is-active` before the start is read as "stopped". That errs on the safe side: the run
    may then stop a unit it did not start.
  - If a stop can't be confirmed, the backstop timer stays armed, and the report and stderr say so.
  - Before the start it arms a systemd timer (`iro-acceptance-backstop-<pid>`) that stops the units about two
    minutes after the planned end. It covers a process killed outright. The run cancels it at the end.
  - A backstop timer left by an earlier run that has ended would fire during this one. So before anything else
    starts, the run does that timer's job: it stops the units the timer lists, then cancels it. If a stop can't be
    confirmed, or the timer's units can't be read, the timer stays armed, nothing starts, and the return code is 3.
    A timer that fired already is only cleared. The report lists each one, with what was done.
- **`--no-start`** starts nothing and stops nothing, apart from the guard.
- **Return codes:** 0 pass, 1 a criterion failed, 2 the guard stopped the run, 3 an error or a refusal.
- **Times:** `t` in the report counts from the first answer of `/state` (the start of the warm-up), for
  the samples, the sensors and the guard.
- **Report:** `runs/<time>-acceptance/` holds `README.md` (the result, then the conditions), `report.json`,
  `samples.jsonl` and `sensors.jsonl`. A partial report is written even when the run ends early.
  `passed` is true only for return code 0. A folder given to `--out` again is overwritten, so give each run its own.

## Verified, and not yet

**Verified on this laptop** (Windows 11, Python 3.14 and 3.12, sim backend):
- **89 tests** (after `405c2c9` on the second laptop, 2026-11-10; 126 on 2026-11-27):
  - arbiter rules;
  - config paths: relative ones are read from where iro was started, also after the pi backend moves
    into `~/pi`; `model_dir` and `python` are under `edgewatch_dir`, a bare `python3` is found on PATH;
  - the decider: situations, menus, the unsure fallback, the never rule, stale answers, the arbiter,
    the hand-over from the reflexes, operator logging, the worker protocol through a stand-in
    edgewatch, and the replay benchmark;
  - reflex decisions;
  - bridge signing, merging and policy;
  - the edgewatch client;
  - the MCP server as a child process speaking ZeroClaw's protocol;
  - the whole service over HTTP;
  - the pi backend and `doctor` against a fake `~/pi`, laid out as the architecture document describes it;
  - voice direction on synthetic two-mic signals: within 3 deg from -70 to +60 deg at 6 dB SNR; the
    voice gate; the turn reflex; and the arecord reader fed by a stand-in process.
- **A live run against the real edgewatch emotion pipeline,** started with the same overrides as
  `iro-perception.service` on a demo clip:
  - IRO read edgewatch's real `/state`;
  - it took the picture size from `/frame.jpg` (720×406, the clip's true size);
  - a heard sentence went through the reflex and a signed webhook to a stand-in agent, whose reply
    came back;
  - MCP calls over stdio moved the sim body.

  That clip has no close-up faces, so the face and emotion path was exercised with edgewatch's state
  format in the tests, not with real faces.
- **`laya-bench` with real models, end to end:**
  - edgewatch ran both emotion models on a 29-second video of faces;
  - real Laya made the decisions, through the decider and the arbiter;
  - `iro doctor` timed it at 1.1-1.2 s per decision on this laptop.

  The results are above.

**Not verified yet:**
- **Anything on IRO itself.** `backend/pi.py` was written from the architecture document, not the
  `~/pi` code.
  - The method calls follow its documented signatures: `Director.play(name, level, hold)`,
    `Eyes.show(name, level, hold, ms)`, `Listener(on_heard, on_speech, is_muted)`, and so on.
  - Constructors are filled in by parameter name.
  - `doctor` prints every signature it relies on. If one differs, the fix belongs in that one file.
  - Also check how `Eyes.show` / `Eyes.look` expect names (lower or upper case), and what
    `set_head_power` / `nudge_rest` take.
- **The bring-up tools against IRO.** Each was tested on this laptop with fakes only, and none has run against IRO
  yet:
  - `iro acceptance`'s `systemctl --user` calls (`start`, `stop`, `is-active`, `show`, and `list-units` for the
    leftover timers) and its `systemd-run --user` backstop timer;
  - `iro_send.py`'s `sftp` uploads (`put`, then `reput` after a drop) and its `ssh` commands on IRO;
  - the sparse clone on IRO (`handoff/iro-bringup-runbook.md`, step 4). Its git steps were checked in a scratch repo
    on the laptop on 2026-11-30, including `sparse.expectFilesOutsideOfPatterns`, with git 2.56 rather than IRO's
    2.47.
- **ZeroClaw itself.** Unsigned executables are blocked on this laptop. `configs/zeroclaw.toml` was
  written from ZeroClaw's docs and config schema in your clone (commit a0c90482e):
  - the webhook channel and its HMAC header;
  - `[[mcp.servers]]` plus `mcp_bundles`;
  - the risk and runtime profiles;
  - Ollama's `num_ctx`;
  - the openclaw persona files.

  Before relying on it, run `zeroclaw --config-dir ~/.config/iro/zeroclaw doctor` on the Pi;
  `iro doctor` also runs it.
- **Speed on the Pi 5.** edgewatch at 640×480 with YuNet at 320 px was measured on IRO on 2026-11-13
  ([`docs/VISION_BENCH.md`](../docs/VISION_BENCH.md), section 2, "On IRO's Pi 5"). Not measured yet:
  - how long the local model takes per turn: expect seconds to tens of seconds, and the first turn
    is the slowest;
  - whether a 3B model calls the tools well. If not, try another model, or Ollama on a LAN machine
    (`uri` in the ZeroClaw config).
- **The person check and the camera's frame-rate cap:**
  - the cap (`camera.enforce_fps`) can't be measured from files, so only unit tests cover it;
  - the person check (`emotion.person_check`) runs in its own thread; it was measured on the laptop
    only (`../handoff/bench/iro-companion-2026-11-27/`).
- **The decider on the Pi:**
  - Laya's time on the Pi 5 (`iro doctor` measures it);
  - the menus and the 45% threshold are first guesses from one clip.
- **The tracking gains** (`[tracking]`) are starting points.
- **Voice direction on the real mics:**
  - room echoes, IRO's motor noise and the real mic spacing aren't tested;
  - `min_sharpness` and `head_deg_per_s` are guesses until `hear-where` and a timed head turn on the
    robot;
  - whether `~/pi`'s Listener can share the mics depends on how it opens them.

## Next, from the architecture document's roadmap

- **Phase 3, hear where:** done in software (`doa.py`, GCC-PHAT on both microphones); it needs
  calibrating on the robot. Two mics can't tell front from back, so a voice from behind reads as
  coming from the side.
- **Phase 4, be safe:** read the wheel-drop switches, add a front ToF sensor and fix the encoders.
  Only after that, consider `allow_agent_drive`.
- **Phase 5, follow:** drive to keep the face centred at about 1 m, as a reflex the agent switches
  on and off.
- **Head angle:** a centre switch or an AS5600 on the head axis would replace the dead-reckoned head
  offset.

## Files

| Path | What |
|---|---|
| `src/iro/service.py` | the body service: wiring, control API, world summary |
| `src/iro/body.py` | the arbiter and every action |
| `src/iro/reflex.py` | tracking, mirroring, greeting, speech reflexes |
| `src/iro/decider.py` | Laya picks scenes: situations, menus, fallback, never rule, stale check, log |
| `src/iro/laya_worker.py` | Laya in edgewatch's venv, JSON lines over pipes |
| `src/iro/laya_bench.py` | `python -m iro laya-bench`: the emotion models as inputs to Laya |
| `src/iro/bridge.py` | what goes to the agent, signing, one turn at a time |
| `src/iro/perception.py` | edgewatch client |
| `src/iro/doa.py` | voice direction from the two head mics (GCC-PHAT), `python -m iro hear-where` |
| `src/iro/mcp_server.py` | the agent's tools (stdio MCP, no SDK) |
| `src/iro/teleop.py` | the keyboard |
| `src/iro/backend/pi.py`, `sim.py` | ~/pi on the robot; print-only for laptops |
| `src/iro/doctor.py` | setup checks and the ~/pi signature report |
| `configs/iro.toml` | every setting, commented |
| `configs/asound.conf.example` | sharing the I2S mics between the Listener and voice direction |
| `configs/zeroclaw.toml` | ZeroClaw config template (agent, model, webhook, MCP, risk profile) |
| `zeroclaw/workspace/*.md` | the agent's identity, character, rules and scene guide |
| `systemd/`, `scripts/install_pi.sh` | services and setup on the Pi |
