# IRO's own software

The programs on IRO's Raspberry Pi 5, for the branch `iro-companion`, the user's branch for developing IRO as a
companion. `pi_prithiveen/` and `pi2/` were fetched over SSH from the second laptop and copied into this repo on
2026-11-13. `pi/` was added on 2026-11-29, as a copy of `pi_prithiveen/`.

| Folder here | On IRO | What it is |
|---|---|---|
| `pi_prithiveen/` | `~/pi_prithiveen` | **The development copy.** At the user's request, `~/pi` (Vaidehi's version: `teleop.py`, `companion.py`, 25 scenes; see [`../handoff/assets/IRO_Architecture_pi.pdf`](../handoff/assets/IRO_Architecture_pi.pdf)) was copied with `cp -a ~/pi ~/pi_prithiveen` on 2026-11-13, and all development happens in the copy. It was identical to `~/pi` then. |
| `pi/` | `~/pi` | **An untouched backup** of the working teleop (Vaidehi's version), copied from `pi_prithiveen/` at `5d296f5`, which was byte-identical to `~/pi` on 2026-11-13. Checked by tree hash against `pi_prithiveen/`; to be checked against IRO's `~/pi` with sha256 before any change on IRO (not done yet). Never edited. |
| `pi2/` | `~/pi2` | **Jay's version**, for reference. It is not developed here. |

## Untouched, and what was left out

The commit that added `pi_prithiveen/` and `pi2/` holds every file exactly as it was on IRO: 228 in
`pi_prithiveen/` and 171 in `pi2/`. Each one was checked against a SHA-256 list made on IRO. Find that commit with
`git log --diff-filter=A --format='%h %s' -- iro-robot/README.md`, and diff against it to see every change made
since.

`pi/` is different. A later commit made it as a copy of `pi_prithiveen/` at `5d296f5`, and it is proven only by tree
hash against that copy (228 files, the same tree as `pi_prithiveen/`). It has not been checked against IRO's `~/pi`
yet; that sha256 check comes before any change on IRO.

The exec bit is kept: 9 executable files in all, 2 in `pi_prithiveen/`, 2 in `pi/` and 5 in `pi2/`.

Left out:
- **Python's caches** (`__pycache__/`), which the repo ignores everywhere.
- **The Vosk speech model**, `mic/models/vosk-model-small-en-us-0.15/` and its `.zip`: 107 MB of weights, which the
  repo keeps out of git. It is byte-identical in `~/pi`, `~/pi2` and `~/pi2/pi`, and it stays on IRO.
  [`vosk-model-small-en-us-0.15.sha256`](vosk-model-small-en-us-0.15.sha256) lists its 15 files. To restore it,
  download `vosk-model-small-en-us-0.15.zip` from https://alphacephei.com/vosk/models, unzip it into `mic/models/`,
  and run `sha256sum -c` on that list from inside `mic/models/`.

Git doesn't keep owners, timestamps or permissions other than the exec bit. Eight files in `~/pi` belong to root
(`mic/listener.py`, `mic/emotion_bank.py` and six `.orig` backups); their copies in `~/pi_prithiveen` belong to
`irorobo`. No file on IRO had CRLF line endings, and `.gitattributes` keeps this folder LF on every machine, so a
checkout is byte-identical to IRO's files.

## The user's rules on IRO

Updated 2026-11-29.

- **Develop only in `~/pi_prithiveen`.** Leave `~/pi` (the working teleop), `~/pi2`, `~/robot-venv`,
  `~/esptool-venv` and the services alone.
- **Git may be set up on IRO, but commits are made on the laptop.** Commit and push only from a checkout of this
  repo on the laptop. Move `pi_prithiveen/` files with tar, scp or rsync over SSH.
- **The firmware is shared.** It lives on the two ESP32 boards, not in a folder, so flashing from any of the three
  folders changes the robot for all of them. Ask before flashing.
- **One program at a time** owns the boards, the camera, the audio card and the camera feed's port 8080. Don't run
  anything from `~/pi_prithiveen` while `~/pi`'s teleop or companion is running.
- **The camera may be opened for step C.** Claude stops and tells the user before edgewatch runs on IRO's camera.
- **The mics still need the user's OK.** Never open them without asking.

## The copy stands on its own

Every program finds its files relative to itself (`Path(__file__)`): the sounds, the Vosk model and the camera
script. Nothing in `pi_prithiveen/` names `~/pi` or `/home/irorobo`, so code run from `~/pi_prithiveen` reads and
writes only that folder. Two things are still shared:
- **`~/robot-venv`** runs the programs (`~/robot-venv/bin/python teleop.py`). Using it is fine; installing into it
  is not. Packages for development go in a venv of the copy's own, for example
  `python3 -m venv --system-site-packages ~/pi_prithiveen/.venv`, which is how `~/robot-venv` was made.
- **`~/esptool-venv`** is what `firmware/flash.sh` uses.

## Moving changes

Run these from the repo root on the laptop, in Git Bash, with `ssh iro` set up (see "Reaching IRO"). On the second
laptop Git Bash's `tar` is blocked by application control, so Python unpacks.

Both leave out what the bring-up adds to `~/pi_prithiveen`: `edgewatch/` (the checkout git feeds), `.venv/` (the
robot venv) and `runs/` (the run reports). Without that, the tar would pull them into the repo, and rsync's `--delete`
would remove them from IRO.

- **From IRO into the repo**, after editing on IRO. This mirrors deletions too:
  ```bash
  ssh iro 'tar -C ~/pi_prithiveen --exclude=__pycache__ --exclude=./mic/models --exclude=./vision-bench --exclude=./edgewatch --exclude=./.venv --exclude=./runs -cf - .' > pp.tar
  python -c "import shutil, tarfile; shutil.rmtree('iro-robot/pi_prithiveen'); tarfile.open('pp.tar').extractall('iro-robot/pi_prithiveen', filter='data')"
  git status --short iro-robot/pi_prithiveen    # review, then commit; a new executable needs git add --chmod=+x
  ```
- **From the repo onto IRO**, the committed state. It overwrites edits made on IRO, so bring those over first:
  ```bash
  git -c core.autocrlf=false archive --format=tar HEAD:iro-robot/pi_prithiveen > pp.tar && scp pp.tar iro:/tmp/pp.tar
  ssh iro 'rm -rf /tmp/pp && mkdir /tmp/pp && tar -C /tmp/pp -xf /tmp/pp.tar && rsync -a --delete --exclude=__pycache__/ --exclude=/mic/models/ --exclude=/vision-bench/ --exclude=/edgewatch/ --exclude=/.venv/ --exclude=/runs/ /tmp/pp/ ~/pi_prithiveen/ && rm -rf /tmp/pp /tmp/pp.tar'
  ```
- **The edgewatch checkout that git feeds** is set up by `handoff/iro-bringup-runbook.md`.

## Reaching IRO

- **The user** reaches IRO through Raspberry Pi Connect (connect.raspberrypi.com), in a browser.
- **A machine on the same network** uses SSH as `irorobo`. IRO's address comes from DHCP (10.129.155.80 on
  2026-11-13), and it answers to `iro.local` (avahi), over IPv6 too. Check its host key: ED25519
  `SHA256:ieA0kFTCUndVWpd7vtVVvtBsGz1b/xvBs/nSaVTQwNc` (labelled `root@raspberrypi`).
- **To authorize a new machine's key,** make one (`ssh-keygen -t ed25519 -f ~/.ssh/iro_ed25519`). Then the user
  pastes this into IRO's shell in Connect, with the new `.pub` line in `K` and the start of its fingerprint in the
  `grep`. The Connect shell once dropped characters from a long paste, and this adds the key only if it arrived
  intact:
  ```bash
  K='ssh-ed25519 AAAA... name'; echo "$K" | ssh-keygen -lf - | grep -q 'SHA256:start' && echo "$K" >> ~/.ssh/authorized_keys; ssh-keygen -lf ~/.ssh/authorized_keys
  ```
  `authorized_keys` also holds another person's key. Leave it.
- **The second laptop** has `~/.ssh/iro_ed25519` and this in `~/.ssh/config`. The private key is not in git.
  ```
  Host iro
      HostName iro.local
      HostKeyAlias iro-pi
      User irorobo
      IdentityFile ~/.ssh/iro_ed25519
      IdentitiesOnly yes
  ```

## What the bring-up added on IRO (2026-11-30)

Everything new lives in `~/pi_prithiveen`, except the user config and the two units. `~/pi`, `~/pi2`, `~/robot-venv`,
`~/esptool-venv`, the firmware and the existing services are untouched. Before any of this, `pi/` was checked against
`~/pi`: 228 of 228 files were sha256-identical.

| On IRO | What it is |
|---|---|
| `~/pi_prithiveen/edgewatch/` | A git checkout of `iro-companion` (sparse: no `models/`), with the 9 model files copied in and sha256-checked. It is fed from the laptop by `GIT_LFS_SKIP_PUSH=1 git push iro iro-companion`. Never commit, checkout, stash or reset there |
| `~/pi_prithiveen/edgewatch/.venv/` | edgewatch's venv: OpenCV 5.0.0.93, onnxruntime 1.31.1, numpy 2.5.4 |
| `~/pi_prithiveen/.venv/` | The body service's venv: system site packages, plus `~/robot-venv`'s own packages, plus `iro` |
| `~/pi_prithiveen/runs/` | The acceptance reports (also in the repo, `handoff/bench/iro-bringup-2026-11-30/`) |
| `~/.config/iro/` | The webhook secret and `iro.env` (the Arducam's by-id path, `configs/iro_fer.yaml`) |
| `~/.local/share/iro/decisions.jsonl` | The body's decision log |
| `~/.config/systemd/user/iro-perception.service`, `iro-body.service` | The two units: installed, **disabled at boot**, stopped |
| `~/.ssh/authorized_keys` | Gained the third laptop's key (`third-laptop-iro`) |

- **How to run it:** `handoff/iro-bringup-runbook.md`. To undo it, see that runbook's last section, or the list
  `install_pi.sh` prints at its end.
- **The camera is on the head, and the head rests tucked inside the shell,** where the camera sees only the inside of
  the shell. Before a camera-only run, lift the head to 90 %, `teleop.py`'s rest height, with
  `~/pi_prithiveen`'s `head.head.Head().lift_to(90)`. Keep the link open for about 15 s, because opening it resets the
  board and the actuator is slow. Tuck it back in afterwards with `lift_home()`. `iro-body`'s Director lifts the head
  by itself when it starts.
- **The camera gives 640x480 only as MJPG.** The IRO profiles set `camera.fourcc: MJPG`, and the frame cap takes its
  30 fps to 15.

## IRO's Pi (2026-11-13)

- Raspberry Pi 5 Model B Rev 1.0, 4 GB, running Debian 13 (trixie) with kernel 6.18.50+rpt-rpi-2712. Its 29 GB SD
  card has 20 GB free. Hostname `iro`.
- Python 3.13.5. `~/robot-venv` sees the system's packages (numpy 2.2.4, pyserial 3.5, picamera2, PyYAML, psutil)
  and adds vosk 0.3.45, srt, websockets and cffi. `~/esptool-venv` has esptool 5.6.0.
- Installed (as of 2026-11-13): git 2.47 (since 2026-11-29 the user allows git on IRO, with commits made on the
  laptop), rsync and gcc 14.2. Not installed: tmux and screen.
- **Power:** a phone charger. The firmware sees no 5 A supply (`usb_max_current_enable=0`, so USB devices share
  600 mA), and the input read 5.03 V while idle. On 2026-11-13 IRO stopped answering near the end of a 100 MB
  transfer from it, and came back from a fresh boot about five minutes later. The journal isn't persistent, so the
  cause is unknown. The vision benchmark's runbook asks for the official 27 W supply.
- Nothing starts from `~/pi` at boot, and no service or cron job refers to it.

## What is in the folders

- **`pi_prithiveen/`:** section 9 of the architecture PDF has the folder map. It also holds `*.orig` and
  `*_before_sleep.*` backups, and `firmware/eyes/iro_expressions_preview.png`, a rendering of the eye expressions.
  On IRO, the vision benchmark's setup sits in `~/pi_prithiveen/vision-bench/`; it is not part of the copy, and this
  repo ignores it.
- **`pi2/`:** 126 of its 171 files are byte-identical to files in `~/pi`. Most of those match the Oct 30 originals
  that `~/pi` keeps as `.orig` backups, and `pi2/pi/` is a whole copy of that original. Jay's own work:
  - `main_loop.py`: asleep until "Hey Iro, wake up", then it listens and reacts through `main_scenes.py`, and it goes
    back to sleep on "good night" or after 10 minutes of silence;
  - its own `eyes/eyes.py`, `mic/listener.py`, `mic/emotion_bank.py` (the PDF says the "my day was so bad" phrase
    fix was made only here), `speaker/sound_player.py`, `speaker/generate_extra_sounds.py`, 24 sounds of its own,
    and `camera/live_view.py`;
  - firmware as Arduino sources (`firmware/*/*.ino`) with their `.bin` files and `flash.sh`;
  - `pi_robot/`: a separate ESP32 drive-node firmware (`drive_node.ino`, its `.bin` and `flash_esp32.sh`) with a
    keyboard teleop that sends the current command 20 times a second. The ESP32 stops the motors after 0.5 s
    without one.
  - Only one version runs at a time, because each one flashes its own firmware onto the boards (the PDF).
