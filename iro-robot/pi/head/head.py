#!/usr/bin/env python3
"""IRO's head (BODY ESP32, over USB): rotation motor + lift (linear actuator).
Speeds are -100..100, and every move is time-limited.

  head = Head()
  head.turn(30, 300)       # + one way, - the other (flip INVERT_HEAD on the ESP32 if needed)
  head.lift(50, 600)       # + up, - down, for 600 ms
  head.lift_up() / head.lift_down()   # full move to the end
  head.lift_to(80)         # lift to 80% height (homes first if the height is unknown)
  head.lift_home()         # all the way down = 0% (re-calibrates the height)
  head.shake(80, 180, 3)   # quick head shake: speed, ms per swing, swings each way
  head.stop()

Test on its own:  python3 head.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esp_link import get_link  # noqa: E402


class Head:
    def __init__(self, verbose=False):
        self.link = get_link("BODY", verbose)

    def turn(self, speed, ms):
        return self.link.send(f"HEAD:{int(speed)},{int(ms)}")

    def lift(self, speed, ms):
        return self.link.send(f"LIFT:{int(speed)},{int(ms)}")

    def lift_up(self):
        return self.link.send("LIFT:UP")

    def lift_down(self):
        return self.link.send("LIFT:DOWN")

    def lift_to(self, percent):
        return self.link.send(f"LIFT:POS:{int(percent)}")

    def lift_home(self):
        return self.link.send("LIFT:HOME")

    def shake(self, speed, ms, count):
        """Quick shake that starts and ends centered (smooth ramps on the ESP32)."""
        return self.link.send(f"HEAD:SHAKE:{int(speed)},{int(ms)},{int(count)}")

    def stop(self):
        self.link.send("HEAD:STOP")
        return self.link.send("LIFT:STOP")


def main():
    head = Head(verbose=True)
    print("Type: left, right (turn 0.3 s),  up, down (lift 0.5 s),")
    print("      top, bottom (full lift),  s (stop),  q to quit")
    try:
        while True:
            c = input("> ").strip().lower()
            if c in ("q", "quit", "exit"):
                break
            if c == "left":
                head.turn(-30, 300)
            elif c == "right":
                head.turn(30, 300)
            elif c == "up":
                head.lift(60, 500)
            elif c == "down":
                head.lift(-60, 500)
            elif c == "top":
                head.lift_up()
            elif c == "bottom":
                head.lift_down()
            elif c == "s":
                head.stop()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        head.stop()


if __name__ == "__main__":
    main()
