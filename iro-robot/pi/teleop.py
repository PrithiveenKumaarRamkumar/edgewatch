#!/usr/bin/env python3
"""IRO teleop: you puppeteer IRO during conversations (great for filming).

Each interaction key plays eyes + sound + head movement, then IRO returns to idle.
Driving is separate, so you can move IRO and react at the same time.

  CONVERSATION   1 hello    2 bye      3 yes      4 no       5 think
                 6 answer   7 huh?     8 listen   9 idle
  FEELINGS       q happy    e laugh    r cheer    t excited  y ooh (compliment)
                 u shy (got a compliment)          i surprised  o tired
                 f annoyed (argue)  g huff  h sad  j comfort
  DRIVE          w/a/s/d or arrow keys (hold to keep moving)   space = stop wheels
  LEVEL          + / -   milder / stronger reactions (1-3)
  DRIVE SPEED    z / c   slower / faster
  HEAD TRIM      , .     nudge head left / right     [ ]  resting height down / up (5%)
  HEAD POWER     n / m   softer / stronger head turning and shaking (10% steps)
  SLEEP / WAKE   v sleep (head down, sleepy eyes)    b wake up
  CAMERA         live feed starts automatically: open the address it prints
  x              STOP everything        ?  show keys        Ctrl+C  quit

Run from this folder:  python3 teleop.py
"""
import select
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for part in ("speaker", "eyes", "wheels", "head"):
    sys.path.insert(0, str(HERE / part))

from eyes import Eyes                  # noqa: E402
from head import Head                  # noqa: E402
from scenes import HEAD_SPEED, Director, Parts   # noqa: E402
from sound_player import SoundPlayer   # noqa: E402
from wheels import Wheels              # noqa: E402

KEYS = {
    "1": "hello", "2": "bye", "3": "yes", "4": "no", "5": "think",
    "6": "answer", "7": "huh", "8": "listen", "9": "idle",
    "q": "happy", "e": "laugh", "r": "cheer", "t": "excited", "y": "ooh",
    "u": "shy", "i": "surprised", "o": "tired",
    "f": "annoyed", "g": "huff", "h": "sad", "j": "comfort",
    "v": "sleep", "b": "wake",
}
HOLD = {"idle", "listen", "sleep", "wake"}   # these stay on until the next key

DRIVE = {"w": (1, 1), "s": (-1, -1), "a": (-0.7, 0.7), "d": (0.7, -0.7),
         "UP": (1, 1), "DOWN": (-1, -1), "LEFT": (-0.7, 0.7), "RIGHT": (0.7, -0.7)}
CAMERA = True           # start the live camera feed (camera/live_view.py) with teleop
CAMERA_PORT = 8080
FIRST_PRESS_MS = 600    # covers the pause before your keyboard starts repeating
REPEAT_MS = 300         # each repeat keeps it going; release = stops shortly after

MENU = """
  CONVERSATION  1 hello  2 bye  3 yes  4 no  5 think  6 answer  7 huh?  8 listen  9 idle
  FEELINGS      q happy  e laugh  r cheer  t excited  y ooh  u shy  i surprised  o tired
                f annoyed  g huff  h sad  j comfort
  DRIVE         w a s d / arrows   space stop     SPEED  z / c
  LEVEL         + / -              HEAD TRIM  , .  (turn)   [ ]  (rest height)
  HEAD POWER    n / m  softer / stronger     SLEEP v   WAKE b
  x STOP all    ? keys    Ctrl+C quit
"""


def read_key():
    """One keypress without Enter. Arrow keys come back as UP/DOWN/LEFT/RIGHT."""
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return line.strip()[:1] if line else "\x03"
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        c = sys.stdin.read(1)
        if c == "\x1b" and select.select([sys.stdin], [], [], 0.02)[0]:
            seq = sys.stdin.read(2)
            return {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT"}.get(seq, "")
        return c
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def start_camera():
    """Run the live camera feed in the background. Returns the process (or None)."""
    script = HERE / "camera" / "live_view.py"
    if not CAMERA or not script.exists():
        return None
    proc = subprocess.Popen([sys.executable, str(script), "--port", str(CAMERA_PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ip = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()[0]
    except (IndexError, OSError):
        ip = "<pi-ip>"
    print(f"Camera: http://{ip}:{CAMERA_PORT}  (or http://localhost:{CAMERA_PORT} on the Pi)")
    return proc


def main():
    camera = start_camera()
    parts = Parts(Eyes(), Wheels(), Head())
    player = SoundPlayer()
    director = Director(parts, player)
    level, speed = 2, 45
    last_drive = ("", 0.0)

    print("IRO teleop ready." + MENU)
    director.play("idle", hold=True)

    try:
        while True:
            key = read_key()
            if key in ("\x03", "\x04"):           # Ctrl+C / Ctrl+D
                break
            k = key.lower() if len(key) == 1 else key

            if k in DRIVE:                        # driving (no printing, it repeats fast)
                lm, rm = DRIVE[k]
                now = time.monotonic()
                ms = REPEAT_MS if last_drive[0] == k and now - last_drive[1] < 0.7 \
                    else FIRST_PRESS_MS
                parts.wheels.drive(lm * speed, rm * speed, ms)
                last_drive = (k, now)
            elif k == " ":
                parts.wheels.stop()
            elif k in KEYS:
                name = KEYS[k]
                director.play(name, level, hold=name in HOLD)
                print(f"-> {name}" + ("" if name in HOLD else f" (level {level})"))
            elif k == "x":
                director.stop()
                print("-> STOP")
            elif k in ("+", "="):
                level = min(3, level + 1); print(f"   level {level}")
            elif k in ("-", "_"):
                level = max(1, level - 1); print(f"   level {level}")
            elif k == "z":
                speed = max(20, speed - 10); print(f"   drive speed {speed}")
            elif k == "c":
                speed = min(100, speed + 10); print(f"   drive speed {speed}")
            elif k == ",":
                parts.head.turn(-director.turn.speed, 60)  # trims are NOT undone later
            elif k == ".":
                parts.head.turn(director.turn.speed, 60)
            elif k == "n":
                print(f"   head power {director.set_head_power(-10)}%")
            elif k == "m":
                print(f"   head power {director.set_head_power(+10)}%")
            elif k == "[":
                print(f"   head rests at {director.nudge_rest(-5)}%")
            elif k == "]":
                print(f"   head rests at {director.nudge_rest(+5)}%")
            elif k == "?":
                print(MENU)
    except KeyboardInterrupt:
        pass
    finally:
        director.stop()
        time.sleep(0.3)
        player.close()
        parts.stop_motors()
        if camera:
            camera.terminate()
        print("Bye!")


if __name__ == "__main__":
    main()
