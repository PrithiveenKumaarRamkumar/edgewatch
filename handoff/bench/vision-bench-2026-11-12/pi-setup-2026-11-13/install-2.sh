#!/usr/bin/env bash
# mediapipe 1.2.2 imports matplotlib when it loads (the runbook's Pi command left it out; the laptop setup has it).
set -euxo pipefail
B=~/pi_prithiveen/vision-bench
export PIP_CACHE_DIR="$B/.pip-cache" PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=60
"$B/.venv/bin/python" -m pip install matplotlib
"$B/.venv/bin/python" -m pip freeze > "$B/pip-freeze.txt"
echo INSTALL2-DONE
