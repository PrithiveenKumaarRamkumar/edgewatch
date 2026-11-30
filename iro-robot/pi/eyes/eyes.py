#!/usr/bin/env python3
"""IRO's eyes (EYES ESP32, over USB).

  eyes = Eyes()
  eyes.show("happy", level=3)          # 1 mild, 2 normal, 3 strong
  eyes.show("sad", level=2, hold=True) # stays until the next show() (teleop)
  eyes.show("shy", level=2, ms=3000)   # exactly 3 seconds, then back to idle
  eyes.look("left")                    # left / right / center
  eyes.blink()

The ESP32 animates everything itself and returns to idle on its own (unless held).

Test on its own:  python3 eyes.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esp_link import get_link  # noqa: E402

EMOTIONS = ("idle", "happy", "sad", "tired", "excited", "comfort",
            "angry", "huff", "shy", "surprised", "confused", "thinking",
            "talking", "listening", "laugh", "sleep", "wake")


class Eyes:
    def __init__(self, verbose=False):
        self.link = get_link("EYES", verbose)

    def show(self, emotion, level=2, hold=False, ms=None):
        """hold=True: stay until the next show(). ms: exact length (0 = hold)."""
        emotion = emotion.lower()
        if emotion not in EMOTIONS:
            print(f"Eyes: unknown emotion '{emotion}'")
            return False
        cmd = f"EMO:{emotion.upper()}:{int(level)}"
        if hold:
            cmd += ":0"
        elif ms is not None:
            cmd += f":{int(ms)}"
        return self.link.send(cmd)

    def look(self, direction):
        return self.link.send(f"LOOK:{direction.upper()}")

    def blink(self):
        return self.link.send("BLINK")


def main():
    eyes = Eyes(verbose=True)
    print("Type an expression (+ level 1-3, e.g. 'shy 3'):")
    print("  " + " ".join(EMOTIONS))
    print("      look left / look right / look center, blink     (q to quit)")
    try:
        while True:
            parts = input("> ").strip().lower().split()
            if not parts:
                continue
            if parts[0] in ("q", "quit", "exit"):
                break
            if parts[0] == "look" and len(parts) > 1:
                eyes.look(parts[1])
            elif parts[0] == "blink":
                eyes.blink()
            else:
                level = int(parts[1]) if len(parts) > 1 and parts[1] in ("1", "2", "3") else 2
                eyes.show(parts[0], level)
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
