#!/usr/bin/env bash
# Flash an IRO board from the Pi. Finds the right board by asking each one its name,
# so the eyes can never get the body firmware by mistake.
#
#   ./flash.sh body                 # bin/body.bin -> BODY board
#   ./flash.sh eyes                 # bin/eyes.bin -> EYES board
#   ./flash.sh eyes bin/eyes_original.bin   # put the original eyes firmware back
#
# Close main_loop.py / companion.py / teleop.py first (they hold the USB ports).
set -euo pipefail
cd "$(dirname "$0")"

BOARD="${1:-}"
case "$BOARD" in
  body|eyes) ;;
  *) echo "Usage: ./flash.sh body|eyes [firmware.bin]"; exit 1 ;;
esac
BIN="${2:-bin/$BOARD.bin}"
[ -f "$BIN" ] || { echo "Firmware not found: $BIN"; exit 1; }

VENV="$HOME/esptool-venv"
if [ ! -x "$VENV/bin/esptool" ] && [ ! -x "$VENV/bin/esptool.py" ]; then
  echo "Installing esptool into $VENV (one time)..."
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q esptool
fi
ESPTOOL="$VENV/bin/esptool"; [ -x "$ESPTOOL" ] || ESPTOOL="$VENV/bin/esptool.py"

echo "Looking for the $BOARD board..."
PORT="$(python3 find_board.py "$BOARD")" || exit 1
echo "Flashing $BIN -> $PORT ($BOARD)"
"$ESPTOOL" --chip esp32 --port "$PORT" --baud 460800 write-flash 0x0 "$BIN"
echo "Done. The $BOARD board has restarted with the new firmware."
