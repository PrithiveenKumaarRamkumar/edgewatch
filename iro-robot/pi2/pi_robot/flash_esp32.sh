#!/usr/bin/env bash
# Flash the BODY (drive) ESP32. Now uses ../firmware/flash.sh, which finds the body board
# by asking each board its name, so it can't flash the eyes board by mistake.
#   ./flash_esp32.sh                 # ../firmware/bin/body.bin (IRO + teleop commands)
#   ./flash_esp32.sh some.bin        # a specific file
# (The previous version of this script is saved as flash_esp32.sh.orig.)
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ $# -gt 0 ]; then BIN="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; set -- "$BIN"; fi
exec "$DIR/../firmware/flash.sh" body "$@"
