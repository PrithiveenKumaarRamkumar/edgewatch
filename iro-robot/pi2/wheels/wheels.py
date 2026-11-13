#!/usr/bin/env python3
"""IRO's wheels (BODY ESP32, over USB). Speeds are -100..100.

  wheels = Wheels()
  wheels.drive(40, 40, 500)    # left, right, milliseconds (always time-limited)
  wheels.forward(40, 500) / wheels.back(40, 500)
  wheels.spin_left(40, 300) / wheels.spin_right(40, 300)
  wheels.stop()

Test on its own:  python3 wheels.py   (prop the robot up so the wheels spin freely)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esp_link import get_link  # noqa: E402


class Wheels:
    def __init__(self, verbose=False):
        self.link = get_link("BODY", verbose)

    def drive(self, left, right, ms):
        return self.link.send(f"DRIVE:{int(left)},{int(right)},{int(ms)}")

    def forward(self, speed, ms):
        return self.drive(speed, speed, ms)

    def back(self, speed, ms):
        return self.drive(-speed, -speed, ms)

    def spin_left(self, speed, ms):
        return self.drive(-speed, speed, ms)

    def spin_right(self, speed, ms):
        return self.drive(speed, -speed, ms)

    def stop(self):
        return self.link.send("DRIVE:STOP")


def main():
    wheels = Wheels(verbose=True)
    speed = 40
    print("Type: f (forward), b (back), l (spin left), r (spin right), s (stop)")
    print("      + / - change speed,  q to quit.   Each move lasts 1 second.")
    try:
        while True:
            c = input("> ").strip().lower()
            if c in ("q", "quit", "exit"):
                break
            if c == "f":
                wheels.forward(speed, 1000)
            elif c == "b":
                wheels.back(speed, 1000)
            elif c == "l":
                wheels.spin_left(speed, 1000)
            elif c == "r":
                wheels.spin_right(speed, 1000)
            elif c == "s":
                wheels.stop()
            elif c == "+":
                speed = min(100, speed + 10)
                print(f"  speed {speed}")
            elif c == "-":
                speed = max(10, speed - 10)
                print(f"  speed {speed}")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        wheels.stop()


if __name__ == "__main__":
    main()
