#!/usr/bin/env python3
"""Scenes for main_loop.py: what IRO does for each feeling once it's awake.

Built on scenes.py (same Scene helpers and Director), but with its own scene list, so
teleop.py and companion.py keep working exactly as before.

  happy / joy   happy sound + happy eyes + a quick head shake
  sad           sad sound + sad eyes, then comforting tones + eyes (head stays up)
  excited       excited sound + eyes
  tired         yawn sound + sleepy eyes
  tired_mind    sighs + sleepy eyes
  ack           "I heard you" blink + boop

While awake the head stays all the way up (main_loop.py lifts it on wake-up).
"""
import time

from scenes import Cancelled, Director, Scene

AWAKE_HEIGHT = 100            # lift % while awake (all the way up, to the limit)
LIFT_FULL_S = 3.3             # full stroke time going UP (LIFT_UP_FULL_MS on the body ESP32;
                              # down is 3.0 s - waits use the slower one)

# Happy head shake per level: (speed -100..100, ms per swing, swings each way)
HAPPY_SHAKE = {1: (70, 200, 2), 2: (80, 180, 3), 3: (90, 160, 4)}

# Turn movement on/off (handy while testing)
HEAD_ENABLED = True
LIFT_ENABLED = True


def _lift_to(s, percent, from_percent):
    """Move the lift and wait (cancellable) until it should be there."""
    if not LIFT_ENABLED:
        return
    s.robot.head_part.lift_to(percent)
    s.wait(abs(percent - from_percent) / 100 * LIFT_FULL_S + 0.15)


def _wait_sound(s, max_s=8.0):
    """Wait (cancellable) until the current sound has finished."""
    s.wait(0.2)                                   # let play_async start
    end = time.monotonic() + max_s
    while s.player.busy and time.monotonic() < end:
        s.wait(0.1)


# ---------------- The scenes ----------------

def happy(s):
    s.start("happy", "happy")
    if HEAD_ENABLED:
        speed, ms, count = HAPPY_SHAKE[s.level]
        s.robot.head_part.shake(speed, ms, count)
    _wait_sound(s)
    s.wait(0.5)


def sad(s):
    """Feel it with you first (sad), then cheer you up (comfort). The head stays up."""
    s.start("sad", "sad")
    _wait_sound(s)
    s.wait(1.0)
    s.robot.emotion("comfort", s.level)           # then: "it's okay, I'm here"
    s.player.play_async("comfort", s.level)
    _wait_sound(s)
    s.wait(0.5)


def excited(s):
    s.start("excited", "excited")
    _wait_sound(s)
    s.wait(0.5)


def tired(s):
    s.start("tired", "tired")
    _wait_sound(s)
    s.wait(0.5)


def tired_mind(s):
    s.start("tired", "tired_mind")
    _wait_sound(s)
    s.wait(0.5)


def ack(s):
    s.robot.blink()
    s.player.rest()
    s.player.play("ack")


MAIN_SCENES = {"happy": happy, "sad": sad, "excited": excited, "tired": tired,
               "tired_mind": tired_mind, "ack": ack}

# emotion_bank feeling -> scene above
FEELING_TO_SCENE = {"content": "happy", "joy": "happy", "excited": "excited", "sad": "sad",
                    "body_tired": "tired", "mind_tired": "tired_mind"}


class MainDirector(Director):
    """scenes.Director, but playing MAIN_SCENES."""

    def play(self, name, level=2, hold=False):
        if name not in MAIN_SCENES:
            print(f"Scene: unknown scene '{name}'")
            return
        level = max(1, min(3, int(level)))
        import threading
        with self._lock:
            self._cancel_current()
            scene = Scene(self.robot, self.player, level, hold)
            t = threading.Thread(target=self._run, args=(name, scene), daemon=True)
            self._scene, self._thread, self.current = scene, t, name
            t.start()

    def _run(self, name, scene):
        try:
            MAIN_SCENES[name](scene)
        except Cancelled:
            pass
        except Exception as e:                    # never let a scene crash the program
            print(f"Scene '{name}' error: {e}")
        finally:
            if self.current == name and self._scene is scene:
                self.current = None
