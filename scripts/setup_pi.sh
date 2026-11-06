#!/usr/bin/env bash
# One-time setup on a Raspberry Pi 5 (64-bit Raspberry Pi OS, Bookworm or Trixie) with a Hailo HAT.
#   AI Kit / AI HAT+ (Hailo-8L 13 TOPS, Hailo-8 26 TOPS) -> apt package hailo-all
#   AI HAT+ 2 (Hailo-10H 40 TOPS, 8 GB, runs Qwen2-VL)    -> apt package hailo-h10-all
# The two packages cannot be installed together. Override detection with HAILO_PKG=hailo-all|hailo-h10-all.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EW="$ROOT/.venv/bin/python -m edgewatch"

echo "== 1/6 system packages"
sudo apt update
sudo apt install -y python3-venv python3-opencv python3-picamera2 git cmake build-essential pciutils

echo "== 2/6 Hailo runtime"
PKG="${HAILO_PKG:-}"
if [ -z "$PKG" ]; then
  if lspci 2>/dev/null | grep -qi "hailo.*10"; then PKG=hailo-h10-all
  elif lspci 2>/dev/null | grep -qi hailo; then PKG=hailo-all
  fi
fi
if [ -n "$PKG" ]; then
  sudo apt install -y dkms
  sudo apt install -y "$PKG"
  echo "   installed $PKG; reboot before first use if the driver was new"
else
  echo "   no Hailo device on PCIe: skipping (the CPU detector will be used)"
fi

echo "== 3/6 Python venv (shares apt's numpy, opencv, picamera2 and hailo_platform)"
python3 -m venv --system-site-packages "$ROOT/.venv"
"$ROOT/.venv/bin/pip" install --upgrade pip
"$ROOT/.venv/bin/pip" install -e "$ROOT[dev]"

echo "== 4/6 llama.cpp"
"$ROOT/scripts/build_llamacpp.sh"

echo "== 5/6 models: detectors and two VLMs to start with"
if command -v hailortcli >/dev/null 2>&1; then
  $EW models download-hef yolov8n yolov11n yolov6n || echo "   HEF download failed: check the Model Zoo version against hailortcli --version"
fi
$EW models download-onnx yolov8n
$EW models download smolvlm-500m lfm25-vl-1.6b-q4

echo "== 6/6 OpenJev with the Verdict CPU backend (separate venv)"
$EW openjev install --backend verdict

$EW doctor || true
cat <<'EOF'

Next:
  .venv/bin/python -m edgewatch openjev run &          # OpenJev on 127.0.0.1:8080 (first start downloads ~0.6 GB)
  .venv/bin/python -m edgewatch run                    # live pipeline + API on 127.0.0.1:8765
  .venv/bin/python -m edgewatch models download <vlm>  # the rest of the benchmark matrix (models list)
EOF
