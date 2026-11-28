#!/usr/bin/env bash
# One-time setup of IRO autonomy on the robot's Raspberry Pi 5 (Raspberry Pi OS, 64-bit).
# Safe to run again: it never overwrites an existing secret, camera choice or ZeroClaw config, and
# it does not enable or start anything (the commands to do so are printed at the end).
#
#   ./scripts/install_pi.sh                        # defaults below
#   IRO_MODEL=qwen3:1.7b PI_DIR=~/pi ./scripts/install_pi.sh
#   IRO_EMOTION=deepface ./scripts/install_pi.sh   # eyes: configs/iro_fer.yaml (default, light) or configs/iro_deepface.yaml
set -euo pipefail

IRO_HOME="$(cd "$(dirname "$0")/.." && pwd)"
PI_DIR="${PI_DIR:-$HOME/pi}"                       # Vaidehi's version: drivers, scenes, firmware
ROBOT_VENV="${ROBOT_VENV:-$HOME/robot-venv}"       # the venv ~/pi already runs in
# edgewatch: the checkout this folder lives in (branch iro-companion), else ~/edgewatch
if [ -f "$IRO_HOME/../configs/iro_fer.yaml" ]; then DEFAULT_EDGEWATCH="$(cd "$IRO_HOME/.." && pwd)"; else DEFAULT_EDGEWATCH="$HOME/edgewatch"; fi
EDGEWATCH="${EDGEWATCH:-$DEFAULT_EDGEWATCH}"       # needs both IRO profiles (iro-companion or later)
MODEL="${IRO_MODEL:-qwen2.5:3b}"
CONF="$HOME/.config/iro"
ZC_DIR="$CONF/zeroclaw"
WORKSPACE="${IRO_WORKSPACE:-$HOME/.local/share/iro/workspace}"
UNITS="$HOME/.config/systemd/user"

say() { printf '\n== %s\n' "$*"; }
warn() { printf '   warning: %s\n' "$*"; }

# Everything that can stop the install runs here, before the first step changes anything.
source "$IRO_HOME/scripts/install_checks.sh"
iro_env_check "$CONF/iro.env" || { echo "   fix that line in $CONF/iro.env, then run this again"; exit 1; }
EMOTION_CONFIG="$(effective_profile "$CONF/iro.env" "${IRO_EMOTION-}")" || { echo "$EMOTION_CONFIG"; exit 1; }   # the one profile used throughout
case "$EMOTION_CONFIG" in
  configs/iro_deepface.yaml) EMOTION=deepface ;;
  *) EMOTION=fer ;;
esac

say "1/7 checks"
[ -f "$PI_DIR/scenes.py" ] || warn "$PI_DIR/scenes.py not found: the pi backend needs the ~/pi folder (set PI_DIR)"
if [ ! -x "$ROBOT_VENV/bin/python" ]; then
  echo "   no $ROBOT_VENV: IRO installs into the venv ~/pi runs in (set ROBOT_VENV)"
  exit 1
fi
for g in dialout audio video; do
  id -nG | grep -qw "$g" || warn "$USER is not in group $g: sudo usermod -aG $g $USER, then log in again"
done

say "2/7 iro into $ROBOT_VENV (standard library only)"
"$ROBOT_VENV/bin/pip" install -e "$IRO_HOME"

say "3/7 edgewatch, the eyes ($EDGEWATCH, $EMOTION) and Laya"
if [ ! -d "$EDGEWATCH" ]; then
  warn "no $EDGEWATCH: clone the edgewatch repo there, check out iro-companion, run this again"
else
  if [ ! -f "$EDGEWATCH/$EMOTION_CONFIG" ]; then
    echo "   $EDGEWATCH has no $EMOTION_CONFIG: check out iro-companion there, then run this again"
    exit 1
  fi
  if [ ! -x "$EDGEWATCH/.venv/bin/python" ]; then
    sudo apt install -y python3-venv
    python3 -m venv "$EDGEWATCH/.venv"
    "$EDGEWATCH/.venv/bin/pip" install --upgrade pip
  fi
  # the versions measured on IRO. A venv made by the old installer also sees apt's OpenCV through system site
  # packages, but the pinned wheel is the one imported
  "$EDGEWATCH/.venv/bin/pip" install -e "$EDGEWATCH[local]" "opencv-python-headless==5.0.0.93" "onnxruntime==1.31.1" "numpy==2.5.4"
  (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config "$EMOTION_CONFIG" emotion install)
  model_check "$EDGEWATCH" "$EMOTION" || { echo "   copy the models above from the laptop, then run this again"; exit 1; }
  (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config "$EMOTION_CONFIG" emotion verify) \
    || { echo "   copy the models from the laptop (models/ comes through Git LFS), then run this again"; exit 1; }
  # Laya for the decider: the checkpoint becomes ONNX without PyTorch (about 2.4 GB of downloads and files)
  if [ ! -f "$EDGEWATCH/models/laya/en/model_int8.onnx" ]; then
    (cd "$EDGEWATCH" && .venv/bin/python -m edgewatch --config configs/local.yaml laya install) \
      || warn "Laya did not install: the decider stays off and the reflex table picks scenes"
  fi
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

say "7/7 systemd user services ($UNITS)"
mkdir -p "$UNITS"
for u in iro-perception iro-body iro-agent; do
  sed -e "s|@IRO_HOME@|$IRO_HOME|g" -e "s|@EDGEWATCH@|$EDGEWATCH|g" \
      -e "s|@ROBOT_PYTHON@|$ROBOT_VENV/bin/python|g" -e "s|@ZEROCLAW@|${ZEROCLAW:-zeroclaw}|g" \
      "$IRO_HOME/systemd/$u.service" > "$UNITS/$u.service"
done
systemctl --user daemon-reload

cat <<EOF

Installed. Nothing is running yet.
  1. Stop the old programs: teleop.py, companion.py and camera/live_view.py (one owner of the boards and camera).
  2. Start:   systemctl --user start iro-perception iro-body iro-agent
  3. Check:   $ROBOT_VENV/bin/python -m iro --set 'decider.edgewatch_dir="$EDGEWATCH"' doctor
  4. Drive:   $ROBOT_VENV/bin/python -m iro teleop      (any key takes control; p hands it back)
  At boot:    systemctl --user enable iro-perception iro-body iro-agent && sudo loginctl enable-linger $USER
  Logs:       journalctl --user -fu iro-body
EOF
