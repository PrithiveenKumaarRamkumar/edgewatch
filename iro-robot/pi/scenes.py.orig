#!/usr/bin/env python3
"""IRO's scenes: what the whole robot does for each emotion.

One scene = sound + eyes + movement together. Both teleop.py and companion.py use
these, so "happy" is exactly the same whether you press 2 or say "what a lovely day".

  director = Director(Parts(eyes, wheels, head), player)
  director.play("happy", level=3)              # plays once (companion mode)
  director.play("happy", level=2, hold=True)   # eyes stay until the next scene (teleop)
  director.stop()                              # everything stops now

Scenes: idle, happy, excited, comfort, tired, tired_mind, ack
"""
import threading
import time

# ---- Turn movement on/off (handy while testing on a table) ----
WHEELS_ENABLED = True
HEAD_ENABLED = True
LIFT_ENABLED = True

# How long a scene lasts in companion mode before returning to idle (seconds, level 2).
# Levels 1 and 3 are scaled by LEVEL_TIME, matching the eyes.
DURATION = {"happy": 3.0, "excited": 4.0, "comfort": 7.0, "tired": 7.0, "tired_mind": 7.0}
LEVEL_TIME = {1: 0.7, 2: 1.0, 3: 1.5}

# Idle noise gaps (seconds): teleop idle is chattier than companion idle.
IDLE_GAP_TELEOP = (4, 9)


class Cancelled(Exception):
    pass


class Parts:
    """Bundles the robot's parts so scenes can use them: eyes, wheels, head."""

    def __init__(self, eyes, wheels, head):
        self.eyes, self.wheels, self.head_part = eyes, wheels, head

    def emotion(self, name, level=2, hold=False):
        self.eyes.show(name, level, hold)

    def blink(self):
        self.eyes.blink()

    def drive(self, left, right, ms):
        self.wheels.drive(left, right, ms)

    def head(self, speed, ms):
        self.head_part.turn(speed, ms)

    def lift(self, speed, ms):
        self.head_part.lift(speed, ms)

    def stop_motors(self):
        self.wheels.stop()
        self.head_part.stop()


class Scene:
    """What a scene function gets: the robot, the player, the level, and timing helpers."""

    def __init__(self, robot, player, level, hold):
        self.robot, self.player, self.level, self.hold = robot, player, level, hold
        self.cancel = threading.Event()

    def wait(self, seconds):
        if self.cancel.wait(seconds):
            raise Cancelled()

    def wait_end(self, name):
        """Hold the scene: forever in teleop (until cancelled), or for its duration."""
        if self.hold:
            self.cancel.wait()
            raise Cancelled()
        self.wait(DURATION[name] * LEVEL_TIME[self.level])

    def pick(self, l1, l2, l3):
        return (l1, l2, l3)[self.level - 1]

    # movement helpers that respect the on/off switches
    def drive(self, left, right, ms):
        if WHEELS_ENABLED:
            self.robot.drive(left, right, ms)

    def head(self, speed, ms):
        if HEAD_ENABLED:
            self.robot.head(speed, ms)

    def lift(self, speed, ms):
        if LIFT_ENABLED:
            self.robot.lift(speed, ms)

    def start(self, emotion, sound):
        """Common start: quiet the idle noises, show the eyes, play the sound."""
        if self.hold:
            self.player.stop_idle()
        else:
            self.player.rest()
        self.robot.emotion(emotion, self.level, hold=self.hold)
        self.player.play_async(sound, self.level)


# ---------------- The scenes ----------------

def idle(s):
    """Blinking, glancing around, little noises now and then. Wheels still."""
    s.robot.stop_motors()
    s.robot.emotion("idle")
    if s.hold:
        s.player.start_idle(gap=IDLE_GAP_TELEOP, first_in=0.5)
        s.cancel.wait()
        raise Cancelled()


def happy(s):
    """^ ^ eyes, happy chirps, a little forward-and-back dance."""
    s.start("happy", "happy")
    speed = s.pick(30, 40, 55)
    for _ in range(s.pick(1, 2, 3)):
        s.drive(speed, speed, 280)
        s.wait(0.35)
        s.drive(-speed, -speed, 280)
        s.wait(0.35)
    if s.level == 3:                      # a happy head wiggle
        s.head(35, 200); s.wait(0.25)
        s.head(-35, 200); s.wait(0.25)
    s.wait_end("happy")


def excited(s):
    """Big buzzing eyes, fast trills, a quick left-right wiggle."""
    s.start("excited", "excited")
    speed = s.pick(35, 45, 60)
    for _ in range(s.pick(2, 3, 4)):
        s.drive(speed, -speed, 140)
        s.wait(0.17)
        s.drive(-speed, speed, 140)
        s.wait(0.17)
    if s.level >= 2:
        s.head(40, 150); s.wait(0.2)
        s.head(-40, 150); s.wait(0.2)
    if s.level == 3:                      # a little "hop"
        s.lift(80, 300); s.wait(0.4)
        s.lift(-80, 300); s.wait(0.4)
    s.wait_end("excited")


def _lowered(s, name, speed, ms):
    """Lower the head, hold the scene, and ALWAYS raise it back (even if cancelled)."""
    s.lift(-speed, ms)
    try:
        s.wait_end(name)
    finally:
        s.lift(speed, ms)
        if LIFT_ENABLED:
            time.sleep(ms / 1000 + 0.05)   # let it finish before the next scene moves


def comfort(s):
    """When you're sad: a soft gentle smile, warm 'it's okay' tones, it rolls a little
    closer and gives a slow, caring nod. It doesn't act sad - it's there for you."""
    s.start("comfort", "comfort")
    s.drive(25, 25, s.pick(300, 500, 700))     # come a little closer
    s.wait(0.8)
    for _ in range(s.pick(1, 1, 2)):           # slow caring nod (down, then back up)
        s.lift(-40, 400)
        try:
            s.wait(0.5)
        finally:                               # always come back up, even if interrupted
            s.lift(40, 450)
        s.wait(0.6)
    s.wait_end("comfort")


def tired(s):
    """Droopy nodding eyes, a yawn, the head slowly sinks."""
    s.start("tired", "tired")
    s.robot.stop_motors()
    _lowered(s, "tired", 40, s.pick(500, 900, 1300))


def tired_mind(s):
    """Same sleepy eyes but with long soft sighs: 'take a break'."""
    s.start("tired", "tired_mind")
    s.robot.stop_motors()
    _lowered(s, "tired_mind", 35, s.pick(300, 600, 900))


def ack(s):
    """'I heard you': one blink and a little boop."""
    s.robot.blink()
    s.player.rest()
    s.player.play("ack")


SCENES = {"idle": idle, "happy": happy, "excited": excited, "comfort": comfort,
          "tired": tired, "tired_mind": tired_mind, "ack": ack}


class Director:
    """Runs one scene at a time. A new scene smoothly replaces the current one."""

    def __init__(self, robot, player):
        self.robot, self.player = robot, player
        self._scene = None
        self._thread = None
        self._lock = threading.Lock()
        self.current = None

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def play(self, name, level=2, hold=False):
        if name not in SCENES:
            print(f"Scene: unknown scene '{name}'")
            return
        level = max(1, min(3, int(level)))
        with self._lock:
            self._cancel_current()
            if name != "idle" and name != "ack" and hold:
                self.player.stop_sound()
            scene = Scene(self.robot, self.player, level, hold)
            t = threading.Thread(target=self._run, args=(name, scene), daemon=True)
            self._scene, self._thread, self.current = scene, t, name
            t.start()

    def stop(self):
        """Emergency stop: motors, sound and scene all stop; eyes go back to idle."""
        with self._lock:
            self.robot.stop_motors()         # wheels stop right away
            self._cancel_current()           # (a lowered head is raised back first)
            self.player.stop_idle()
            self.player.stop_sound()
            self.robot.emotion("idle")
            self.current = None

    def _cancel_current(self):
        if self._scene:
            self._scene.cancel.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)     # lets it raise the head back first
        self._scene = self._thread = None

    def _run(self, name, scene):
        try:
            SCENES[name](scene)
        except Cancelled:
            pass
        except Exception as e:               # never let a scene crash the program
            print(f"Scene '{name}' error: {e}")
        finally:
            if self.current == name and self._scene is scene:
                self.current = None
