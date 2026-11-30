# IRO bring-up runbook (2026-11-30)

These are the exact steps for installing and first running IRO's eyes and body on the robot. They follow the design
`docs/superpowers/specs/2026-11-29-iro-bringup-design.md` (decisions D1-D21), and they record what ran and what it
printed in `handoff/iro-bringup-rulings.md`.

**Who runs what:**
- Claude runs every step from the laptop's repo root, in Git Bash, except step 0, which is the user's.
- Commands for IRO run through `ssh iro '...'`.

**One stop, before step 9:** Claude tells the user before edgewatch runs on IRO's camera, and waits for their word.

**Never, at any step:**
- touch `~/pi`, `~/pi2`, `~/robot-venv`, `~/esptool-venv`, the firmware or an existing service;
- open the mics;
- flash the ESP32s;
- run anything long;
- run anything from `~/pi_prithiveen` while `~/pi`'s teleop or companion runs.

**The shell is Git Bash.** In it, always quote remote paths (`"~/..."`), and put `MSYS_NO_PATHCONV=1` before any
command that passes one. Otherwise Git Bash rewrites `~/x` and `/home/...` into `C:/...` paths before Python sees
them. `iro_send.py` refuses such paths, but quoting avoids the round trip.

Set these in each shell:

```bash
cd /c/Users/TEMP.NUNET.000/Desktop/iro/edgewatch
SP="C:/Users/TEMPNU~1.000/AppData/Local/Temp/claude/aa4032b75850f79f/7d0630b8-eedd-4d4f-ae9a-dca139d7ed2e/scratchpad"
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
sed 's/^[^ ]*/iro-pi/' "$SP/iro-hostkey.txt" >> ~/.ssh/known_hosts      # only after the fingerprint matched
ssh iro 'hostname; uptime'
```

## 2. Survey, read-only

```bash
ssh iro 'pgrep -af "teleop.py|companion.py|live_view.py|main_loop.py" || echo "none of ~/pi programs running";
  ss -ltn | grep -E ":(8080|8765|8770|8771)\b" || echo "ports free";
  vcgencmd measure_temp; vcgencmd get_throttled; vcgencmd measure_clock arm; vcgencmd pmic_read_adc EXT5V_V 2>/dev/null;
  free -m; df -h ~; ls ~; ls -la ~/pi_prithiveen;
  ~/robot-venv/bin/python -m pip freeze --local;
  systemctl --user list-unit-files "iro-*" --no-pager; systemctl --user list-units --type=service --no-pager | head -20;
  command -v v4l2-ctl || echo "no v4l2-ctl"; ls -l /dev/v4l/by-id/ 2>&1;
  python3 --version; git --version; cat /proc/device-tree/model; echo' 2>&1 | tee "$SP/iro-survey.txt"
```

**Stop and tell the user only if** a `~/pi` program is running (one program owns the boards and the camera), or if
disk or memory is short.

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
  cd edgewatch; git sparse-checkout set --no-cone "/*" "!/models/"; GIT_LFS_SKIP_SMUDGE=1 git checkout iro-companion;
  echo "models/" >> .git/info/exclude; git remote remove origin; git config receive.denyCurrentBranch updateInstead;
  git log --oneline -1; git status --short | head; rm ../edgewatch.bundle'
git remote add iro iro:pi_prithiveen/edgewatch 2>/dev/null || true
```

- **Run the copy in the background** (Claude's Bash tool with `run_in_background`). A copy over the hotspot can
  outlast the tool's 10-minute limit. If the tool kills a run, the `.part` stays, and the next run resumes it.
- **Later updates:** `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`.
- **Nothing is committed on IRO.** A local edit there makes a push refuse, which is the point.

## 5. The models (D4, D6)

```bash
MSYS_NO_PATHCONV=1 .venv/Scripts/python iro-autonomy/scripts/iro_send.py --models . "~/pi_prithiveen/edgewatch"
ssh iro 'cd ~/pi_prithiveen/edgewatch && ls -la models/emotion models/yolo models/laya/en && git status --short | head'
```

That is about 0.8 GB, 780 MB of it Laya's int8 model. Each file is resumed after a drop and sha256-checked before
it's renamed into place.

- **Run it in the background**, as in step 4.
- **If two "no answer in 510 s" lines appear,** IRO's SD card is the slow part, not the link. Stop the run and look
  at IRO (`dmesg`, `df`) rather than waiting out every retry.

## 6. Install (step B, D1-D12)

```bash
ssh iro 'cd ~/pi_prithiveen/edgewatch/iro-autonomy && IRO_EMOTION=fer ./scripts/install_pi.sh' 2>&1 | tee "$SP/iro-install.log"
```

**What it does:**
- it makes `~/pi_prithiveen/.venv`, with system site packages plus `~/robot-venv`'s own packages, then `iro`;
- it makes `~/pi_prithiveen/edgewatch/.venv` with the pinned OpenCV, onnxruntime and numpy wheels, which pip
  downloads on IRO;
- it checks the models and runs `emotion verify`, which loads them once with no camera;
- it checks Laya's files;
- it writes `~/.config/iro/` (the secret and `iro.env`, with the camera's by-id path) and the two user units;
- it runs no `sudo`, no agent and no Ollama.

If pip fails on the hotspot, run it again: the installer is safe to repeat.

## 7. Check it: `iro doctor` (no camera, no serial port)

```bash
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro doctor' 2>&1 | tee "$SP/iro-doctor.txt"
```

**Expected:**
- the `~/pi_prithiveen` drivers' signatures match `backend/pi.py`;
- Laya int8 is timed;
- "perception not running" (it isn't started yet);
- the agent is skipped.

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

## 9. STOP: tell the user

Starting `iro-body` also starts `iro-perception` (`Wants=`), so this stop comes before any start of either unit, and
before any `iro acceptance` run.

Before anything runs edgewatch on IRO's camera, tell the user:
- what will run: `iro-perception`, edgewatch's emotion profile `configs/iro_fer.yaml`, on the camera from step C;
- how they will see it: the dashboard on the laptop through an SSH tunnel;
- how long: a short run under the temperature guard.

Then wait for their word.

## 10. The demo: IRO's camera with the dashboard on the laptop (D15)

```bash
ssh -N -L 8765:127.0.0.1:8765 iro          # run in the background; it carries IRO's dashboard to the laptop
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --units iro-perception --seconds 180 --note "demo; no cooler; <power supply>" --out runs/demo-perception' 2>&1 | tee "$SP/iro-demo.txt"
```

While it runs, open http://127.0.0.1:8765/ in the laptop's browser (PowerShell: `Start-Process http://127.0.0.1:8765/`).
It shows IRO's camera, the faces, the emotion timeline and the predictions, the same dashboard as on the laptop.

The acceptance tool:
- refuses to start if IRO is already at 85 °C or its temperature can't be read;
- starts the unit;
- arms a backstop timer that stops the unit even if the tool dies;
- measures it;
- stops it at 85 °C or after 3 minutes;
- always stops what it started, and checks that it stopped.

Run it over `ssh` with no `-t`. A dropped session sends SIGHUP, and the tool turns that into a clean stop.

Check the backstop once, during this first run, from a second shell:
- `ssh iro 'systemctl --user list-timers --all "iro-acceptance-*"'` lists the timer while the run is going;
- after the run it is gone.

If a stop couldn't be confirmed, the timer stays armed on purpose and says so.

## 11. Step D: the short acceptance run (D16, D17, D19)

```bash
ssh iro 'cd ~/pi_prithiveen && .venv/bin/python -m iro acceptance --units iro-perception iro-body --seconds 120 --note "step D; no cooler; <power supply>" --out runs/acceptance-1' 2>&1 | tee "$SP/iro-acceptance.txt"
```

**What runs:** the body on the real backend, which drives the eyes, the head and the sounds, never the wheels. The mics
stay off, there is no agent, and Laya's decider is on.

**The criteria:**
- delivered fps 15 ± 10%;
- frame-age p95 under 0.2 s;
- person-result age at most 1.0 s;
- no dropped frames;
- peak memory and CPU share recorded.

**The 30-minute run** waits for the cooler.

## 12. Bring the results back, and stop

```bash
scp -r iro:pi_prithiveen/runs "handoff/bench/iro-bringup-2026-11-30/"    # then remove any frames or personal data before committing
ssh iro 'systemctl --user stop iro-body iro-perception; systemctl --user is-active iro-body iro-perception || true'
```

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
