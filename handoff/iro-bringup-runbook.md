# IRO bring-up runbook (2026-11-30)

These are the exact steps for installing and first running IRO's eyes and body on the robot. They follow the design
`docs/superpowers/specs/2026-11-29-iro-bringup-design.md` (decisions D1-D21), and they record what ran and what it
printed in `handoff/iro-bringup-rulings.md`.

**Who runs what:**
- Claude runs every step from the laptop's repo root, in Git Bash, except step 0, which is the user's.
- Commands for IRO run through `ssh iro '...'`.

**One stop, at step 9:** Claude tells the user before edgewatch runs on IRO's camera, and waits for their word.

**Never, at any step:**
- touch `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv`, the firmware or an existing service;
- open the mics;
- flash the ESP32s;
- run anything long;
- run anything from `~/pi_prithiveen` while `~/pi`'s teleop or companion runs;
- run `git checkout`, `git stash` or `git reset` in `~/pi_prithiveen/edgewatch` once step 5 has copied the models in.
  Step 4's own first checkout comes before that. Step 4 says why.

**The shell is Git Bash.** In it, always quote remote paths (`"~/..."`), and put `MSYS_NO_PATHCONV=1` before any
command that passes one. Otherwise Git Bash rewrites `~/x` and `/home/...` into `C:/...` paths before Python sees
them. `iro_send.py` refuses such paths, but quoting avoids the round trip.

**Long steps run in the background:** steps 4, 5, 6, 10 and 11 use Claude's Bash tool with `run_in_background`. The
tool stops a command in the foreground after 10 minutes, and a background run leaves the shell free for the checks
that go with it.

**A dropped ssh session doesn't stop what it started on IRO.** sshd sends no signal to a session that has no
terminal (none of these use `-t`), so the command runs on to its end. After a drop, start nothing new until the
step's own check says it has ended (steps 6, 10 and 11).

Set these in each shell. `SP` is this session's own scratchpad folder, the one Claude's system prompt names, written
with forward slashes. `mkdir -p` makes it again if a cleanup removed it.

```bash
cd /c/Users/TEMP.NUNET.000/Desktop/iro/edgewatch
SP="<this session's scratchpad folder>"
mkdir -p "$SP"
```

## 0. The user authorizes this laptop's key (Raspberry Pi Connect)

The user pastes this one line into IRO's shell in Pi Connect. It adds the key only if the whole line arrived:

```bash
K='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIImK6ClmHXZDylJOAhO571DGKbqiEnlIWsm1f+4L24Ki third-laptop-iro'; echo "$K" | ssh-keygen -lf - | grep -q 'SHA256:EckT4//+LqvOH7r9v4MAcUDZqcEnyH7ye1ko7' && echo "$K" >> ~/.ssh/authorized_keys; ssh-keygen -lf ~/.ssh/authorized_keys
```

The last command lists every authorized key, and the new one ends `third-laptop-iro`. If `iro.local` doesn't resolve
from the laptop, the user also runs `hostname -I` and gives Claude the address. Then `HostName` in `~/.ssh/config`
changes to that address.

## 1. Connect, checking IRO's host key first

```bash
ssh-keyscan -t ed25519 iro.local > "$SP/iro-hostkey.txt" 2>/dev/null
ssh-keygen -lf "$SP/iro-hostkey.txt"     # must show SHA256:ieA0kFTCUndVWpd7vtVVvtBsGz1b/xvBs/nSaVTQwNc
grep -v '^#' "$SP/iro-hostkey.txt" | sed 's/^[^ ]*/iro-pi/' >> ~/.ssh/known_hosts      # only after the fingerprint matched
ssh iro 'hostname; uptime'
```

## 2. Survey, read-only

```bash
ssh iro 'pgrep -af "[t]eleop.py|[c]ompanion.py|[l]ive_view.py|[m]ain_loop.py" || echo "none of ~/pi programs running";
  ss -ltn | grep -E ":(8080|8765|8770|8771)\b" || echo "ports free";
  vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm; vcgencmd pmic_read_adc EXT5V_V 2>/dev/null;
  free -m; df -h ~; ls ~; ls -la ~/pi_prithiveen;
  ls -d ~/pi_prithiveen/.venv ~/pi_prithiveen/edgewatch ~/pi_prithiveen/runs ~/.config/iro ~/.local/share/iro 2>&1;
  PYTHONDONTWRITEBYTECODE=1 ~/robot-venv/bin/python -m pip freeze --local;
  systemctl --user list-unit-files "iro-*" --no-pager; systemctl --user list-units --all "iro-*" --no-pager;
  systemctl --user list-units --type=service --no-pager | head -20;
  command -v v4l2-ctl || echo "no v4l2-ctl"; ls -l /dev/v4l/by-id/ 2>&1;
  python3 --version; git --version; cat /proc/device-tree/model; echo' 2>&1 | tee "$SP/iro-survey.txt"
```

`PYTHONDONTWRITEBYTECODE=1` keeps that read of `~/robot-venv` from writing `.pyc` files into it. The brackets in the
`pgrep` pattern keep it from matching the shell that runs this survey, whose command line holds the same names.

**Stop and tell the user if:**
- a `~/pi` program is running (one program owns the boards and the camera);
- port 8765 or 8770 is in use (edgewatch's dashboard and the body's control API need them);
- any `iro-*` user unit already exists, is loaded or is enabled;
- any of `~/pi_prithiveen/.venv`, `~/pi_prithiveen/edgewatch`, `~/pi_prithiveen/runs`, `~/.config/iro` or
  `~/.local/share/iro` already exists: the installer would reuse it and change it, and the undo would delete it;
- disk or memory is short.

## 3. Check the backup against IRO's `~/pi` (before any change on IRO)

```bash
ssh iro 'cd ~/pi && find . -type f ! -path "*/__pycache__/*" ! -path "./mic/models/*" -print0 | xargs -0 sha256sum' > "$SP/pi-on-iro.sha256"
.venv/Scripts/python -I - "$SP/pi-on-iro.sha256" <<'EOF'
import hashlib, pathlib, sys
iro = {}
for line in open(sys.argv[1], encoding="utf-8"):
    h, p = line.rstrip("\n").split("  ", 1)
    iro[p[2:]] = h
base = pathlib.Path("iro-robot/pi")
repo = {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in base.rglob("*") if p.is_file()}
only_iro = sorted(set(iro) - set(repo)); only_repo = sorted(set(repo) - set(iro))
diff = sorted(p for p in set(iro) & set(repo) if iro[p] != repo[p])
print(f"IRO {len(iro)} files, repo {len(repo)}; only on IRO {only_iro}; only in repo {only_repo}; different {diff}")
EOF
```

- **Expected:** 228 files each side and no differences. The repo's `iro-robot/**` is LF, and IRO's files had no CRLF
  (2026-11-13).
- **If `~/pi` changed since 2026-11-13:** refresh the backup from IRO first. Fetch it with `tar` over ssh and unpack
  it into `iro-robot/pi/` with Python, the way `iro-robot/README.md` describes for `pi_prithiveen/`. Commit it as
  "Refresh the ~/pi backup from IRO", then push. Only then go on.

## 4. Git on IRO (D3): a bundle, a sparse clone, then pushes

```bash
git bundle create "$SP/iro-companion.bundle" iro-companion
MSYS_NO_PATHCONV=1 .venv/Scripts/python iro-autonomy/scripts/iro_send.py "$SP/iro-companion.bundle" "~/pi_prithiveen/edgewatch.bundle"
ssh iro 'set -e; cd ~/pi_prithiveen; test ! -e edgewatch;
  GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout -b iro-companion edgewatch.bundle edgewatch;
  cd edgewatch; git sparse-checkout set --no-cone "/*" "!/models/"; git config sparse.expectFilesOutsideOfPatterns true;
  GIT_LFS_SKIP_SMUDGE=1 git checkout iro-companion;
  echo "models/" >> .git/info/exclude; git remote remove origin; git config receive.denyCurrentBranch updateInstead;
  git log --oneline -1; git status --short | head; rm ../edgewatch.bundle'
git remote add iro iro:pi_prithiveen/edgewatch 2>/dev/null || true
```

- **Run the copy in the background** (Claude's Bash tool with `run_in_background`). A copy over the hotspot can
  outlast the tool's 10-minute limit. If the tool kills a run, the `.part` stays, and the next run resumes it.
- **Why `sparse.expectFilesOutsideOfPatterns`:** git tracks the models as Git LFS pointers, and this checkout leaves
  `models/` out. Without the setting, git 2.36 and later (IRO has 2.47) stops leaving a model alone once step 5 puts
  the real file there:
  - without git-lfs on IRO, `git status` shows the model as changed, and every push is refused;
  - with git-lfs, the push goes through, but it deletes the real models.

  With the setting, both stay clean. This was checked in a scratch repo on 2026-11-30.
- **Later updates:** `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`. A push never updates a model on IRO: a model
  changed on the laptop is sent again with step 5's command.
- **Nothing is committed or edited on IRO.** So a refused push ("Working directory has unstaged changes", or "would
  be overwritten") means the checkout on IRO no longer matches its last commit. Then:
  - stop, and look with step 5's check;
  - tell the user;
  - never run `git checkout`, `git stash` or `git reset` in that checkout to clear it. Each can replace the real
    models with Git LFS pointer text, or delete them.

## 5. The models (D4, D6)

```bash
MSYS_NO_PATHCONV=1 .venv/Scripts/python iro-autonomy/scripts/iro_send.py --models . "~/pi_prithiveen/edgewatch"
ssh iro 'cd ~/pi_prithiveen/edgewatch && ls -la models/emotion models/yolo models/laya/en;
  echo "status:"; git status --short; echo "models git no longer leaves alone:"; git ls-files -v models/ | grep -v "^S "; echo "(end)"'
```

That is about 0.8 GB, 780 MB of it Laya's int8 model. Each file is resumed after a drop and sha256-checked before
it's renamed into place. `iro_send.py` refuses a model that is still a Git LFS pointer on the laptop, before it sends
anything: run `git lfs pull` there first.

- **Expected:** after the listing, the three marker lines (`status:`, `models git no longer leaves alone:` and
  `(end)`) with nothing between them:
  - `git status --short` must print nothing;
  - every model keeps its `S` mark (skip-worktree), so git leaves it alone.

  If anything else prints, stop and tell the user: pushes would be refused, or would delete the models (step 4).
- **Run it in the background**, as in step 4.
- **If two "no answer in 510 s" lines appear,** IRO's SD card is the slow part, not the link. Stop the run and look
  at IRO (`dmesg`, `df`) rather than waiting out every retry.

## 6. Install (step B, D1-D12)

```bash
ssh iro 'cd ~/pi_prithiveen/edgewatch/iro-autonomy && IRO_EMOTION=fer ./scripts/install_pi.sh' 2>&1 | tee "$SP/iro-install.log"
```

**Run it in the background:** pip downloads over the hotspot can outlast the tool's 10-minute limit.

**What it does:**
- it makes `~/pi_prithiveen/.venv`, with system site packages plus `~/robot-venv`'s own packages, then `iro`;
- it makes `~/pi_prithiveen/edgewatch/.venv` with the pinned OpenCV, onnxruntime and numpy wheels, which pip
  downloads on IRO;
- it checks the models and runs `emotion verify`, which loads them once with no camera;
- it checks Laya's files;
- it writes `~/.config/iro/` (the secret and `iro.env`, with the camera's by-id path) and the two user units;
- it runs no `sudo`, no agent and no Ollama.

If pip fails on the hotspot, run it again: the installer is safe to repeat. After a dropped session, first check that
the last run has ended: `ssh iro "pgrep -af '[i]nstall_pi|[p]ip install'"` must print nothing. Two at once would
share one venv.

## 7. Check it: `iro doctor` (no camera, no serial port)

```bash
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro doctor' 2>&1 | tee "$SP/iro-doctor.txt"
```

**Expected,** by the section headings doctor prints:
- **"body (backend pi)":** "ok" for each driver, with its signatures printed below it. An "ok" means only that the
  methods exist, not that their arguments are the ones `backend/pi.py` passes;
- **"ears":** voice direction off;
- **"eyes (edgewatch)":** one FAIL, "edgewatch not answering ... start iro-perception", because it isn't started yet.
  So doctor ends with "1 failure(s)" and exits 1;
- **"decider (Laya)":** Laya int8 timed, in ms per decision;
- **"body service":** a warning, since it isn't running;
- **"brain (ZeroClaw + Ollama)":** warnings only. Doctor still runs these checks: the agent isn't installed, and
  nothing says "skipped".

**The gate for step 11 (D19)** comes from this output:
- no FAIL in "body (backend pi)" or "decider (Laya)";
- each signature doctor prints, compared by eye with how `iro-autonomy/src/iro/backend/pi.py` calls it (the list at
  the top of that file).

**On a signature mismatch:** fix `iro-autonomy/src/iro/backend/pi.py` on the laptop, test it, commit it, push it to
IRO with `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`, then run doctor again.

## 8. Step C: the camera's modes (approved; it opens the camera, and nothing is saved)

```bash
ssh iro 'D=$(ls /dev/v4l/by-id/*-video-index0 | head -n1); echo "$D";
  if command -v v4l2-ctl >/dev/null; then v4l2-ctl -d "$D" --info --list-formats-ext --list-ctrls; fi' 2>&1 | tee "$SP/iro-camera-modes.txt"
ssh iro 'cd ~/pi_prithiveen/edgewatch && .venv/bin/python - <<"EOF"
import cv2, glob, time
dev = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))[0]
for fps in (15, 30):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); cap.set(cv2.CAP_PROP_FPS, fps)
    for _ in range(5): cap.read()
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < 10:
        n += cap.read()[0]
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
    print(f"asked {fps} fps: {cap.get(3):.0f}x{cap.get(4):.0f} {fourcc}, driver says {cap.get(5):.1f} fps, delivered {n/10:.1f} fps")
    cap.release()
EOF' 2>&1 | tee -a "$SP/iro-camera-modes.txt"
```

If there is no `v4l2-ctl`, the OpenCV part alone answers the question: does the camera give 15 fps at 640×480, or does
the cap do the work? Apt is not used (D14).

**Then the same camera through edgewatch's own code and the IRO profile** (D22), with a 2 s warm-up and 20 s timed.
It prints the `[camera]` line with the mode read back, the delivered rate and the gaps between frames:

```bash
ssh iro 'cd ~/pi_prithiveen/edgewatch && .venv/bin/python - <<"EOF"
import glob, statistics, time
from edgewatch.camera import open_camera
from edgewatch.config import Settings
dev = sorted(glob.glob("/dev/v4l/by-id/*-video-index0"))[0]
cam = open_camera(Settings.load("configs/iro_fer.yaml").pipeline["camera"], dev)
t0 = time.monotonic()
while time.monotonic() - t0 < 2:
    cam.read()
ts, t0 = [], time.monotonic()
while time.monotonic() - t0 < 20 and (f := cam.read()) is not None:
    ts.append(f.t)
gaps = [b - a for a, b in zip(ts, ts[1:])]
print(f"{cam.mode}; delivered {len(ts) / (ts[-1] - ts[0]):.2f} fps; gap max {max(gaps) * 1e3:.1f} ms; over 100 ms: {sum(g > 0.1 for g in gaps)}")
cam.close()
EOF'
```

On 2026-11-30 it gave V4L2 MJPG 640x480 with the driver at 30 fps, 15.03 fps delivered, gaps of 59.8-96.1 ms
(median 64.0), and none over 100 ms. Without MJPG in the profile, the camera falls back to 1280x720 YUYV at 10 fps.

## 9. STOP: tell the user

Starting `iro-body` also starts `iro-perception` (`Wants=`), so this stop comes before any start of either unit, and
before any `iro acceptance` run.

Before anything runs edgewatch on IRO's camera, tell the user all that follows, since no other stop comes after this
one:
- **the head lift (step 10, first):** the camera sits on the head, which rests tucked inside the body's shell and
  sees only the shell. So the head lift rises to 90 %, the rest height `teleop.py`'s Director uses
  (`scenes.REST_HEIGHT`), through `~/pi_prithiveen`'s own head driver. The board homes it first (all the way down),
  then raises it. At the end of the session it is tucked back in (step 12);
- **the demo (step 10):** `iro-perception`, edgewatch's emotion profile `configs/iro_fer.yaml`, on the camera from step
  C. They watch it on the laptop's dashboard, through an SSH tunnel. About 3 to 5 minutes, under the temperature guard;
- **a cool-down:** IRO rests until it reads below 70 °C;
- **then step D (step 11):** `iro-body` as well, on the real backend. It moves the eyes, turns the head and plays
  sounds, with Laya choosing the scenes. No wheels, no mics and no agent. About 2.5 to 4 minutes, under the guard.

Then wait for their word.

## 10. The demo: IRO's camera with the dashboard on the laptop (D15)

First the head goes up, so the camera clears the shell. This is what `teleop.py`'s Director does when it starts. The
board homes the lift, then raises it to 90 %, and the command returns at once while the slow actuator moves:

```bash
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -c "import sys; sys.path.insert(0, \".\"); from head.head import Head; print(Head().lift_to(90))"'
```

```bash
ssh -N -L 8765:127.0.0.1:8765 iro          # in the background: it carries IRO's dashboard to the laptop
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --units iro-perception --seconds 180 --note "demo; no cooler; <power supply>" --out runs/demo-perception' 2>&1 | tee "$SP/iro-demo.txt"   # in the background too
```

**Run both in the background** (Claude's Bash tool with `run_in_background`), so the checks below can run while the
demo goes.

Once the dashboard answers, confirm the camera's mode from the running service:
`curl -s http://127.0.0.1:8765/state` through the tunnel shows `camera_mode` (MJPG 640x480, `mismatch` null) and
`frame_size` [640, 480]. Don't use `iro doctor` during the demo: it times Laya and loads the CPU.

While it runs, open http://127.0.0.1:8765/ in the laptop's browser (PowerShell: `Start-Process http://127.0.0.1:8765/`).
It shows IRO's camera, the faces, the emotion timeline and the predictions, the same dashboard as on the laptop.

The acceptance tool:
- refuses to start if IRO is already at 85 °C, if its temperature can't be read, or while another `iro acceptance`
  runs;
- first does the job of a backstop timer left by an earlier run that has ended: it stops the units that timer lists,
  then cancels it;
- starts the unit;
- arms a backstop timer that stops the unit even if the tool dies;
- measures it;
- stops it at 85 °C or after 3 minutes;
- always stops what it started, and checks that it stopped.

**Each run gets its own `--out`.** A report folder used again is overwritten, so a second demo is
`runs/demo-perception-2`.

**If the session drops,** the run doesn't notice. sshd sends no signal to a session without a terminal, and the tool
runs over `ssh` with no `-t`. So it runs on to its planned end, with the guard on, then stops the units and writes
its report. Start nothing new until this prints no process line, then `inactive` or `failed` for each unit.
`failed` means a unit missed its stop timeout and was killed, which the tool also counts as stopped:

```bash
ssh iro "pgrep -af '[i]ro acceptance'; systemctl --user is-active iro-perception iro-body"
```

The brackets keep `pgrep` from matching the shell that runs it.

Check the backstop once, while this first run goes:
- `ssh iro 'systemctl --user list-timers --all "iro-acceptance-*"'` lists the timer while the run is going;
- after the run it is gone.

If a stop couldn't be confirmed, the timer stays armed on purpose and says so.

## Before step 11: the gate and a cool-down

- **The gate (D19):** step 7's doctor output had no FAIL in "body (backend pi)" or "decider (Laya)", and each
  signature it printed matches how `backend/pi.py` calls it. If not, fix `pi.py` first (step 7).
- **The cool-down:** wait until IRO reads below 70 °C, or the guard may end step D early. Run this in the background.
  It returns within 10 minutes:

  ```bash
  ssh iro 'for i in $(seq 40); do [ "$(cat /sys/class/thermal/thermal_zone0/temp)" -lt 70000 ] && break; sleep 15; done; vcgencmd measure_temp'
  ```

  If it still reads 70 °C or more, tell the user instead of starting step 11.

## 11. Step D: the short acceptance run (D16, D17, D19)

```bash
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --units iro-perception iro-body --seconds 120 --note "step D; no cooler; <power supply>" --out runs/acceptance-1' 2>&1 | tee "$SP/iro-acceptance.txt"
```

**Run it in the background,** as in step 10, with its own `--out` (a rerun is `runs/acceptance-2`). After a dropped
session, the same check as in step 10 comes before anything new.

**What runs:** the body on the real backend, which drives the eyes, the head and the sounds, never the wheels. The mics
stay off, there is no agent, and Laya's decider is on.

**The criteria:**
- delivered fps 15 ± 10%;
- frame-age p95 under 0.2 s;
- person-result age at most 1.0 s;
- no frames lost (for a live camera, edgewatch counts them as `late`);
- peak memory and CPU share recorded.

Frame age counts from when edgewatch read the frame from the camera. A frame that waited in the camera's V4L2 buffer
before that is older than the report says (the report notes this too).

**The 30-minute run** waits for the cooler.

## 12. Bring the results back, and stop

```bash
D="handoff/bench/iro-bringup-2026-11-30"     # dated by the day the runs ran
mkdir -p "$D"
scp -r "iro:pi_prithiveen/runs/*" "$D/"       # then remove any frames or personal data before committing
ssh iro 'systemctl --user stop iro-body iro-perception; systemctl --user is-active iro-body iro-perception || true'
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -c "import sys; sys.path.insert(0, \".\"); from head.head import Head; print(Head().lift_home())"'   # tuck the head back in, as IRO rests by default
```

`$D` exists before the copy, and the copy names the contents of `runs/`, not the folder. So each run's folder lands
in `$D` under the name it had on IRO, such as `$D/acceptance-1`.

Close the dashboard tunnel by its `ssh` process. Stopping the background task leaves `ssh` running, and it holds port
8765 (2026-11-30, ruling 27). In PowerShell:
`Get-NetTCPConnection -LocalPort 8765 -State Listen | ForEach-Object { Stop-Process -Id $_.OwningProcess }`.
Then tuck the head back in (above), and check that both units read `inactive` and no `iro-acceptance-*` timer is left.

Then:
- write up the results, with their conditions (power supply, no cooler, temperature);
- commit, and push to GitHub and to IRO;
- update `handoff/README.md`.

## Undo everything (only if the user asks)

```bash
ssh iro 'systemctl --user stop iro-body iro-perception; rm -f ~/.config/systemd/user/iro-*.service; systemctl --user daemon-reload;
  rm -rf ~/.config/iro ~/.local/share/iro ~/pi_prithiveen/.venv ~/pi_prithiveen/edgewatch ~/pi_prithiveen/runs'
```

To remove this laptop's key from IRO, delete the line ending `third-laptop-iro` in `~/.ssh/authorized_keys`.
