#!/usr/bin/env bash
# The vision benchmark's own venv on IRO (docs/VISION_BENCH.md section 5), everything inside ~/pi_prithiveen/vision-bench.
set -euxo pipefail
B=~/pi_prithiveen/vision-bench
export PIP_CACHE_DIR="$B/.pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=60
python3 -m venv "$B/.venv"
"$B/.venv/bin/python" -m pip install -e "$B/edgewatch[cv,local]" "opencv-python-headless==5.0.0.93" "onnxruntime==1.31.1"
"$B/.venv/bin/python" -m pip install --no-deps mediapipe==1.2.2 absl-py flatbuffers
"$B/.venv/bin/python" -m pip freeze > "$B/pip-freeze.txt"
echo INSTALL-DONE
