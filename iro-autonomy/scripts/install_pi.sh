#!/usr/bin/env bash
# One-time setup of IRO autonomy on the robot's Raspberry Pi 5 (Raspberry Pi OS, 64-bit).
# Safe to run again: it never overwrites an existing secret, camera choice or ZeroClaw config, and
# it does not enable or start anything (the commands to do so are printed at the end).
#
# It never runs sudo, and never writes to ~/pi, ~/pi2, ~/robot-venv or ~/esptool-venv: it stops when PI_DIR,
# ROBOT_VENV or EDGEWATCH is one of them or inside one (a path must be absolute; ~ is expanded). The code, the
# venvs and the edgewatch checkout go under PI_DIR. The config and secret (~/.config/iro), the decisions log
# (~/.local/share/iro) and the units (~/.config/systemd/user) go where they always do; the uninstall list at the
# end names them all.
#
# Defaults:
#   PI_DIR=~/pi_prithiveen            the development copy of ~/pi
#   ROBOT_VENV=$PI_DIR/.venv          the venv the body service runs in (made with --system-site-packages)
#   EDGEWATCH=<this checkout>         else $PI_DIR/edgewatch; its own .venv has no system packages
# Opt-ins (all off unless set to 1):
#   IRO_MICS=1           the body service opens IRO's microphones (speech.enabled=true)
#   IRO_AGENT=1          ZeroClaw, Ollama and the iro-agent unit
#   IRO_LAYA_INSTALL=1   run `laya install` (heavy on a Pi: copy the files from the laptop instead)
# Others:
#   IRO_EMOTION=deepface ./scripts/install_pi.sh   # eyes: configs/iro_fer.yaml (default, light) or configs/iro_deepface.yaml
#   IRO_MODEL=qwen3:1.7b IRO_AGENT=1 ./scripts/install_pi.sh
set -euo pipefail

IRO_HOME="$(cd "$(dirname "$0")/.." && pwd)"
PI_DIR="${PI_DIR:-$HOME/pi_prithiveen}"            # the development copy of ~/pi: drivers, scenes, firmware
ROBOT_VENV="${ROBOT_VENV:-$PI_DIR/.venv}"          # the venv iro runs in (a new one; ~/robot-venv is left alone)
# edgewatch: the checkout this folder lives in (branch iro-companion), else under PI_DIR
if [ -f "$IRO_HOME/../configs/iro_fer.yaml" ]; then DEFAULT_EDGEWATCH="$(cd "$IRO_HOME/.." && pwd)"; else DEFAULT_EDGEWATCH="$PI_DIR/edgewatch"; fi
EDGEWATCH="${EDGEWATCH:-$DEFAULT_EDGEWATCH}"       # needs both IRO profiles (iro-companion or later)
MODEL="${IRO_MODEL:-qwen2.5:3b}"
CONF="$HOME/.config/iro"
ZC_DIR="$CONF/zeroclaw"
WORKSPACE="${IRO_WORKSPACE:-$HOME/.local/share/iro/workspace}"
UNITS="$HOME/.config/systemd/user"
ZEROCLAW=""
IRO_UNITS="iro-perception iro-body"                # the units this run installs
if [ "${IRO_AGENT:-}" = 1 ]; then IRO_UNITS="$IRO_UNITS iro-agent"; fi

say() { printf '\n== %s\n' "$*"; }
warn() { printf '   warning: %s\n' "$*"; }

# Everything that can stop the install runs here, before the first step changes anything.
source "$IRO_HOME/scripts/install_checks.sh"
protected_path_check PI_DIR "$PI_DIR" || exit 1
protected_path_check ROBOT_VENV "$ROBOT_VENV" || exit 1
protected_path_check EDGEWATCH "$EDGEWATCH" || exit 1
protected_path_check IRO_WORKSPACE "$WORKSPACE" || exit 1
protected_path_check IRO_HOME "$IRO_HOME" || exit 1
# From here on the absolute, clean paths are the ones used and rendered into the units
PI_DIR="$(normalize_path "$PI_DIR")"
ROBOT_VENV="$(normalize_path "$ROBOT_VENV")"
EDGEWATCH="$(normalize_path "$EDGEWATCH")"
iro_env_check "$CONF/iro.env" || { echo "   fix that line in $CONF/iro.env, then run this again"; exit 1; }
EMOTION_CONFIG="$(effective_profile "$CONF/iro.env" "${IRO_EMOTION-}")" || { echo "$EMOTION_CONFIG"; exit 1; }   # the one profile used throughout
case "$EMOTION_CONFIG" in
  configs/iro_deepface.yaml) EMOTION=deepface ;;
  *) EMOTION=fer ;;
esac

say "1/7 checks"
[ -f "$PI_DIR/scenes.py" ] || warn "$PI_DIR/scenes.py not found: the pi backend needs the robot code in PI_DIR (set PI_DIR)"
for g in dialout audio video; do
  id -nG | grep -qw "$g" || warn "$USER is not in group $g: ask for it to be added (usermod -aG $g $USER), then log in again. This script does not do it"
done

say "2/7 iro into $ROBOT_VENV (standard library only)"
if [ ! -x "$ROBOT_VENV/bin/python" ] || [ ! -x "$ROBOT_VENV/bin/pip" ]; then
  # made like ~/robot-venv: it sees apt's numpy, pyserial and picamera2. A half-made venv from a failed run is
  # completed (python3 -m venv works on an existing folder)
  make_venv "$ROBOT_VENV" --system-site-packages || exit 1
fi
venv_check "$ROBOT_VENV" || exit 1
if [ -x "$HOME/robot-venv/bin/python" ]; then
  # the packages ~/robot-venv added itself (vosk, srt, websockets, cffi). It is only read: nothing is written there,
  # not even .pyc files
  FREEZE="$(mktemp)"
  trap 'rm -f "$FREEZE"' EXIT
  PYTHONDONTWRITEBYTECODE=1 "$HOME/robot-venv/bin/python" -m pip freeze --local --exclude-editable > "$FREEZE"
  "$ROBOT_VENV/bin/python" -m pip install -r "$FREEZE"
  rm -f "$FREEZE"
else
  warn "no ~/robot-venv to copy the package list from: if the drivers fail to import something, pip install it into $ROBOT_VENV"
fi
"$ROBOT_VENV/bin/python" -m pip install -e "$IRO_HOME"

say "3/7 edgewatch, the eyes ($EDGEWATCH, $EMOTION) and Laya"
if [ ! -d "$EDGEWATCH" ]; then
  warn "no $EDGEWATCH: clone the edgewatch repo there, check out iro-companion, run this again"
else
  if [ ! -f "$EDGEWATCH/$EMOTION_CONFIG" ]; then
    echo "   $EDGEWATCH has no $EMOTION_CONFIG: check out iro-companion there, then run this again"
    exit 1
  fi
  if [ ! -x "$EDGEWATCH/.venv/bin/python" ] || [ ! -x "$EDGEWATCH/.venv/bin/pip" ]; then
    # no system packages: the pinned OpenCV wheel is the only one this venv sees
    make_venv "$EDGEWATCH/.venv" || exit 1
    "$EDGEWATCH/.venv/bin/python" -m pip install --upgrade pip
  fi
  venv_check "$EDGEWATCH/.venv" || exit 1
  # the versions measured on IRO. A venv made by an older installer also sees apt's OpenCV through system site
  # packages, but the pinned wheel is the one imported
  "$EDGEWATCH/.venv/bin/python" -m pip install -e "$EDGEWATCH[local]" "opencv-python-headless==5.0.0.93" "onnxruntime==1.31.1" "numpy==2.5.4"
  (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config "$EMOTION_CONFIG" emotion install)
  model_check "$EDGEWATCH" "$EMOTION" || { echo "   copy the models above from the laptop, then run this again"; exit 1; }
  (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config "$EMOTION_CONFIG" emotion verify) \
    || { echo "   copy the models from the laptop (models/ comes through Git LFS), then run this again"; exit 1; }
  # Laya for the decider. Converting the checkpoint takes minutes of full load and about 2.4 GB on a Pi, so it
  # runs only when asked; the usual way is to copy the converted files from the laptop
  if [ "${IRO_LAYA_INSTALL:-}" = 1 ] && [ ! -f "$EDGEWATCH/models/laya/en/model_int8.onnx" ]; then
    (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config configs/local.yaml laya install) \
      || warn "Laya did not install: the decider stays off and the reflex table picks scenes"
  fi
  laya_check "$EDGEWATCH" \
    || warn "Laya is not complete: the decider stays off and the reflex table picks scenes until the files above are copied from the laptop (handoff/iro-bringup-runbook.md)"
fi

say "4/7 secret and camera ($CONF)"
mkdir -p "$CONF"
chmod 700 "$CONF"
if [ ! -s "$CONF/webhook_secret" ]; then
  (umask 077 && python3 -c 'import secrets; print(secrets.token_hex(32))' > "$CONF/webhook_secret")
  echo "   new webhook secret in $CONF/webhook_secret"
fi
if [ ! -f "$CONF/iro.env" ]; then
  cam="$(ls /dev/v4l/by-id/*-video-index0 2>/dev/null | head -n 1 || true)"
  printf 'IRO_CAMERA=%s\n' "${cam:-0}" > "$CONF/iro.env"
  echo "   camera ${cam:-0} (change it in $CONF/iro.env)"
fi
if ! grep -q '^IRO_EMOTION_CONFIG=' "$CONF/iro.env"; then
  printf 'IRO_EMOTION_CONFIG=%s\n' "$EMOTION_CONFIG" >> "$CONF/iro.env"
  echo "   emotion model $EMOTION ($EMOTION_CONFIG; switch it in $CONF/iro.env)"
fi

if [ "${IRO_AGENT:-}" = 1 ]; then
  say "5/7 ZeroClaw config ($ZC_DIR) and the agent's workspace ($WORKSPACE)"
  ZEROCLAW="$(command -v zeroclaw || true)"
  if [ -z "$ZEROCLAW" ] && [ -x "$HOME/.cargo/bin/zeroclaw" ]; then ZEROCLAW="$HOME/.cargo/bin/zeroclaw"; fi
  [ -n "$ZEROCLAW" ] || warn "zeroclaw not found: install it (README, 'The brain'), then run this again"
  mkdir -p "$ZC_DIR" "$WORKSPACE"
  chmod 700 "$ZC_DIR"
  for f in IDENTITY.md SOUL.md AGENTS.md TOOLS.md USER.md; do
    ln -sfn "$IRO_HOME/zeroclaw/workspace/$f" "$WORKSPACE/$f"
  done
  if [ -f "$ZC_DIR/config.toml" ]; then
    echo "   keeping the existing $ZC_DIR/config.toml (compare it with configs/zeroclaw.toml)"
  else
    secret="$(cat "$CONF/webhook_secret")"
    (umask 077 && sed -e "s|@MODEL@|$MODEL|g" -e "s|@WORKSPACE@|$WORKSPACE|g" \
        -e "s|@PYTHON@|$ROBOT_VENV/bin/python|g" -e "s|@WEBHOOK_SECRET@|$secret|g" \
        "$IRO_HOME/configs/zeroclaw.toml" > "$ZC_DIR/config.toml")
    echo "   wrote $ZC_DIR/config.toml (model $MODEL)"
  fi

  say "6/7 the local model ($MODEL)"
  if command -v ollama >/dev/null 2>&1; then
    ollama pull "$MODEL"
  else
    warn "Ollama is not installed: see https://ollama.com/download/linux, then: ollama pull $MODEL"
  fi
else
  say "5/7 ZeroClaw: skipped (IRO_AGENT=1 installs the agent)"
  say "6/7 Ollama: skipped (IRO_AGENT=1 installs the agent)"
fi

say "7/7 systemd user services ($UNITS)"
mkdir -p "$UNITS"
IRO_SET=""
if [ "${IRO_MICS:-}" = 1 ]; then IRO_SET="--set speech.enabled=true"; fi   # the mics open only when asked for
BODY_FLAGS="--no-agent"
if [ "${IRO_AGENT:-}" = 1 ]; then BODY_FLAGS=""; fi
for u in $IRO_UNITS; do
  sed -e "s|@IRO_HOME@|$IRO_HOME|g" -e "s|@EDGEWATCH@|$EDGEWATCH|g" -e "s|@PI_DIR@|$PI_DIR|g" \
      -e "s|@ROBOT_PYTHON@|$ROBOT_VENV/bin/python|g" -e "s|@ZEROCLAW@|${ZEROCLAW:-zeroclaw}|g" \
      -e "s|@IRO_SET@|$IRO_SET|g" -e "s|@BODY_FLAGS@|$BODY_FLAGS|g" \
      "$IRO_HOME/systemd/$u.service" > "$UNITS/$u.service"
done
systemctl --user daemon-reload

# the uninstall list names only what this run could have made, and only paths strictly inside PI_DIR
RM_LINES=""
for d in "$ROBOT_VENV" "$EDGEWATCH/.venv" "$EDGEWATCH"; do
  note=""
  if [ "$d" = "$EDGEWATCH" ]; then note="   # the checkout: skip this line to keep the code"; fi
  case "$d" in
    "$PI_DIR"/?*) RM_LINES="$RM_LINES  rm -rf $d$note
" ;;
    *) RM_LINES="$RM_LINES  # $d is not inside $PI_DIR: remove it yourself if you want it gone
" ;;
  esac
done

cat <<EOF

Installed. Nothing is running yet, and nothing starts at boot.
  1. Stop the old programs: teleop.py, companion.py and camera/live_view.py (one owner of the boards and camera).
  2. Start:   systemctl --user start $IRO_UNITS
     Stop:    systemctl --user stop $IRO_UNITS
  3. Check:   $ROBOT_VENV/bin/python -m iro --set 'decider.edgewatch_dir="$EDGEWATCH"' --set 'backend.pi_dir="$PI_DIR"' doctor
  4. Drive:   $ROBOT_VENV/bin/python -m iro teleop      (any key takes control; p hands it back)
  5. Dashboard, from the laptop:   ssh -N -L 8765:127.0.0.1:8765 iro      then http://127.0.0.1:8765/
  6. A short run with a report:    $ROBOT_VENV/bin/python -m iro acceptance --seconds 120
  At boot:    systemctl --user enable $IRO_UNITS && sudo loginctl enable-linger $USER
  Logs:       journalctl --user -fu iro-body

To remove everything this installed (nothing else was changed):
  systemctl --user stop iro-perception iro-body iro-agent
  rm -f ~/.config/systemd/user/iro-perception.service ~/.config/systemd/user/iro-body.service ~/.config/systemd/user/iro-agent.service
  systemctl --user daemon-reload
  rm -rf ~/.config/iro ~/.local/share/iro
$RM_LINES
EOF
