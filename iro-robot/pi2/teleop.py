#!/usr/bin/env python3
"""IRO teleop mode: you choose what the robot does, one key at a time.

  1  idle     idle noises in rotation, blinking, glancing left and right
  2  happy    happy chirps, ^ ^ eyes, little forward-and-back dance
  3  comfort  warm "it's okay" tones, gentle smiling eyes, comes closer and nods
  4  tired    yawn, droopy eyes, head sinks
  5  excited  fast trills, big buzzing eyes, quick wiggle
  6  STOP     everything stops right away
  + / -       stronger / milder (level 1-3) for the next scene
  q           quit

Each scene stays on until you press another key (press it again to replay).
No Enter needed. Run from this folder:  python3 teleop.py
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for part in ("speaker", "eyes", "wheels", "head"):
    sys.path.insert(0, str(HERE / part))

from eyes import Eyes                  # noqa: E402
from head import Head                  # noqa: E402
from scenes import Director, Parts     # noqa: E402
from sound_player import SoundPlayer   # noqa: E402
from wheels import Wheels              # noqa: E402

KEYS = {"1": "idle", "2": "happy", "3": "comfort", "4": "tired", "5": "excited"}
MENU = """
  1 idle   2 happy   3 comfort   4 tired   5 excited   6 STOP
  + / -  level up / down        q  quit
"""


def read_key():
    """One keypress without Enter (falls back to a typed line if not a terminal)."""
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return line.strip()[:1] if line else "q"
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    robot = Parts(Eyes(), Wheels(), Head())
    player = SoundPlayer()
    director = Director(robot, player)
    level = 2

    print("IRO teleop ready." + MENU)
    director.play("idle", hold=True)
    print("-> idle")

    try:
        while True:
            key = read_key().lower()
            if key == "q":
                break
            if key in KEYS:
                name = KEYS[key]
                director.play(name, level, hold=True)
                print(f"-> {name}" + ("" if name == "idle" else f" (level {level})"))
            elif key == "6":
                director.stop()
                print("-> STOP")
            elif key in ("+", "="):
                level = min(3, level + 1)
                print(f"   level {level}")
            elif key in ("-", "_"):
                level = max(1, level - 1)
                print(f"   level {level}")
            elif key in ("h", "?"):
                print(MENU)
    except KeyboardInterrupt:
        pass
    finally:
        director.stop()
        time.sleep(0.2)
        player.close()
        robot.stop_motors()
        print("Bye!")


if __name__ == "__main__":
    main()
