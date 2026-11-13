#!/usr/bin/env python3
"""IRO's scenes: eyes + sound + head movement together, for each interaction.

Wheels are NOT used here: driving is separate (WASD in teleop.py).
The head has no encoder, so every head move is small and balanced, and the head is
always moved back by the same amount at the end of a scene, even if the scene is
cut short by another key. Head shakes run on the body ESP32 (smooth ramps, always end
centered). The lift goes back to REST_HEIGHT (in %) after every scene.

  director = Director(Parts(eyes, wheels, head), player)
  director.play("hello", level=2)             # plays once, then IRO goes back to idle
  director.play("listen", level=2, hold=True) # stays until the next scene
  director.stop()                             # everything stops now

Conversation: hello bye yes no think answer huh listen
Feelings:     happy laugh cheer excited tired tired_mind ooh shy surprised
              annoyed huff sad comfort
Other:        idle ack sleep wake
"""
import threading
import time

# ---- Head movement settings ----
HEAD_ENABLED = True      # head rotation motor
LIFT_ENABLED = True      # up/down actuator
HEAD_SPEED = 55          # 0-100. Gentle: the head has no encoder to find its way back.
LIFT_SPEED = 100         # the actuator is slow, so it runs at full speed
LEVEL_TIME = {1: 0.7, 2: 1.0, 3: 1.4}   # milder / stronger = shorter / longer
REST_HEIGHT = 90         # lift % between scenes: high, with a little room to perk up
LIFT_UP_FULL_S = 3.3     # full stroke time going up (matches the body ESP32)

# Head shakes per scene and level: (speed 0-100, ms per swing, swings each way).
# "happy" uses the values from Jay's version; the others are tuned around them.
SHAKES = {
    "happy":   {1: (70, 200, 2), 2: (80, 180, 3), 3: (90, 160, 4)},
    "laugh":   {1: (80, 140, 2), 2: (85, 130, 3), 3: (90, 120, 4)},
    "excited": {1: (80, 160, 2), 2: (85, 150, 3), 3: (90, 140, 4)},
    "cheer":   {1: (85, 150, 3), 2: (90, 140, 3), 3: (90, 130, 4)},
    "no":      {1: (70, 240, 1), 2: (75, 220, 2), 3: (80, 200, 2)},
    "annoyed": {1: (80, 150, 1), 2: (85, 140, 2), 3: (90, 130, 3)},
    "bye":     {1: (65, 260, 1), 2: (70, 240, 2), 3: (70, 240, 2)},
}
SWING_GAP_S, END_BRAKE_S = 0.04, 0.08    # match HEAD_SWING_GAP_MS / HEAD_BRAKE_MS on the ESP32

# Idle noise gaps (seconds) while holding idle in teleop
IDLE_GAP_TELEOP = (4, 9)


class Cancelled(Exception):
    pass


class Parts:
    """Bundles the robot's parts: eyes, wheels, head."""

    def __init__(self, eyes, wheels, head):
        self.eyes, self.wheels, self.head = eyes, wheels, head

    def stop_motors(self):
        self.wheels.stop()
        self.head.stop()


class Axis:
    """One head motor. Remembers how far it has moved (in ms of running) so it can
    always come back to where it started."""

    def __init__(self, send, speed, enabled):
        self.send, self.speed, self.enabled = send, speed, enabled
        self.net = 0.0            # +ms means it's that far in the + direction
        self._dir = 0
        self._start = 0.0
        self._ms = 0

    def move(self, direction, ms):
        if not self.enabled or ms <= 0:
            return
        self._settle()
        self.send(direction * self.speed, int(ms))
        self._dir, self._start, self._ms = direction, time.monotonic(), ms

    def stopped(self):
        """Call after a STOP command: count only the part that actually ran."""
        self._settle()

    def restore(self):
        """Move back to where it started (blocks until done)."""
        self._settle()
        if abs(self.net) < 15:
            self.net = 0.0
            return
        back = -1 if self.net > 0 else 1
        ms = abs(self.net)
        self.send(back * self.speed, int(ms))
        time.sleep(ms / 1000 + 0.05)
        self.net = 0.0

    def _settle(self):
        if self._dir:
            ran = min((time.monotonic() - self._start) * 1000, self._ms)
            self.net += self._dir * ran
            self._dir = 0


class LiftAxis(Axis):
    """The lift: moves like Axis, but always goes back to an exact height (REST_HEIGHT %),
    which the body ESP32 keeps track of. So it can't slowly drift lower."""

    def __init__(self, head, speed, enabled, rest):
        super().__init__(head.lift, speed, enabled)
        self.head, self.rest = head, rest

    def restore(self):
        self._settle()
        if self.enabled:
            self.head.lift_to(self.rest)
            if abs(self.net) >= 15:
                time.sleep(abs(self.net) * 1.1 / 1000 + 0.1)   # up is ~10% slower
        self.net = 0.0


class Scene:
    """What a scene function gets: helpers for eyes, sound, head and timing."""

    def __init__(self, parts, player, turn, lift, level, hold):
        self.parts, self.player = parts, player
        self._turn, self._lift = turn, lift
        self.level, self.hold = level, hold
        self.T = LEVEL_TIME[level]
        self.head_power = 100     # % of the normal head speed (teleop n / m keys)
        self.cancel = threading.Event()
        self.replaced = False     # True when another scene took over (keeps the head going)
        self.t0 = time.monotonic()

    # timing
    def wait(self, seconds):
        if seconds > 0 and self.cancel.wait(seconds):
            raise Cancelled()

    def until(self, total_s):
        """Wait until total_s seconds after the scene started (or forever if held)."""
        if self.hold:
            self.cancel.wait()
            raise Cancelled()
        self.wait(total_s - (time.monotonic() - self.t0))

    def pick(self, l1, l2, l3):
        return (l1, l2, l3)[self.level - 1]

    # eyes + sound
    def eyes(self, name, seconds, level=None):
        lvl = level or self.level
        ms = 0 if self.hold else int(seconds * 1000)
        self.parts.eyes.show(name, lvl, ms=ms)

    def sound(self, category, level=None):
        if self.hold:
            self.player.stop_idle()
        else:
            self.player.rest()
        self.player.play_async(category, level or self.level)

    # head (all balanced; Director moves it back at the end)
    def turn(self, direction, ms):
        self._turn.move(direction, ms * self.T)

    def lift(self, direction, ms):
        self._lift.move(direction, ms * self.T)

    def shake(self, name):
        """Quick side-to-side head shake (SHAKES[name] for this level). Runs on the ESP32
        with smooth ramps and always ends centered. Waits until it's done."""
        speed, ms, count = SHAKES[name][self.level]
        speed = max(1, min(100, round(speed * self.head_power / 100)))
        if HEAD_ENABLED:
            self.parts.head.shake(speed, ms, count)
        self.wait((2 * count * ms) / 1000 + 2 * count * SWING_GAP_S + END_BRAKE_S)

    def nod(self, ms, times=1):
        """Down, then back up (the actuator is slow, so nods are gentle)."""
        for _ in range(times):
            self.lift(-1, ms); self.wait(ms * self.T / 1000 + 0.1)
            self.lift(+1, ms); self.wait(ms * self.T / 1000 + 0.1)


# ---------------- The scenes ----------------
# Head turn direction: +1 / -1. If IRO turns the "wrong" way for huff/shy,
# flip INVERT_HEAD in the body ESP32 firmware.

def idle(s):
    s._turn.restore()                         # head back to its start position first
    s._lift.restore()
    s.parts.eyes.show("idle")
    if s.hold:
        s.player.start_idle(gap=IDLE_GAP_TELEOP, first_in=0.5)
        s.cancel.wait()
        raise Cancelled()


def hello(s):
    dur = 2.5 * s.T
    s.eyes("happy", dur)
    s.sound("hello")
    s.turn(+1, 150); s.lift(+1, 400)          # head tilts and perks up
    s.wait(0.9)
    s.turn(-1, 150)
    s.until(dur)


def bye(s):
    dur = 2.5 * s.T
    s.eyes("happy", dur, level=1)
    s.sound("bye")
    s.shake("bye")                                # slow little "wave"
    s.until(dur)


def yes(s):
    dur = 1.8 * s.T
    s.eyes("happy", dur, level=1)
    s.sound("yes")
    s.nod(450, times=s.pick(1, 1, 2))
    s.until(dur)


def no(s):
    dur = 1.8 * s.T
    s.eyes("angry", dur, level=1)
    s.sound("no")
    s.shake("no")                                 # "no-no" head shake
    s.until(dur)


def think(s):
    dur = 3.0 * s.T
    s.eyes("thinking", dur)
    s.sound("think")
    s.turn(+1, 150)                           # tilt and hold while thinking
    s.until(dur)


def answer(s):
    dur = s.pick(1.6, 2.6, 3.6)
    s.eyes("talking", dur)
    s.sound("answer")
    end = time.monotonic() + dur - 0.4
    d = +1
    while time.monotonic() < end:             # small "talking" head moves
        s.turn(d, 70); s.wait(0.45)
        s.turn(-d, 70); s.wait(0.45)
        d = -d
    s.until(dur)


def huh(s):
    dur = 2.5 * s.T
    s.eyes("confused", dur)
    s.sound("huh")
    s.turn(-1, 180)                           # puzzled head tilt
    s.until(dur)


def listen(s):
    dur = 6.0
    s.eyes("listening", dur)
    s.sound("listen")
    s.nod(300)
    s.until(dur)


def happy(s):
    dur = 3.0 * s.T
    s.eyes("happy", dur)
    s.sound("happy")
    s.lift(+1, 500)                               # perks up while it wiggles
    s.shake("happy")                              # quick happy head wiggle
    s.lift(-1, 500)
    s.until(dur)


def laugh(s):
    dur = 2.5 * s.T
    s.eyes("laugh", dur)
    s.sound("laugh")
    s.shake("laugh")
    s.until(dur)


def cheer(s):
    dur = 3.5 * s.T
    s.eyes("excited", dur, level=3)
    s.sound("cheer")
    s.lift(+1, 600)
    s.shake("cheer")
    s.lift(-1, 600)
    s.until(dur)


def excited(s):
    dur = 3.5 * s.T
    s.eyes("excited", dur)
    s.sound("excited")
    s.shake("excited")
    s.until(dur)


def tired(s):
    dur = 6.0 * s.T
    s.eyes("tired", dur)
    s.sound("tired")
    s.lift(-1, 900)                           # head slowly sinks (comes back up at the end)
    s.until(dur)


def tired_mind(s):
    dur = 6.0 * s.T
    s.eyes("tired", dur)
    s.sound("tired_mind")
    s.lift(-1, 600)
    s.until(dur)


def ooh(s):
    dur = 2.2 * s.T
    s.eyes("surprised", dur, level=1)
    s.sound("ooh")
    s.lift(+1, 500)
    s.until(dur)


def shy(s):
    dur = 4.0 * s.T
    s.eyes("shy", dur)
    s.sound("shy")
    s.turn(-1, 200); s.lift(-1, 400)          # bashful look away
    s.until(dur)


def surprised(s):
    dur = 2.2 * s.T
    s.eyes("surprised", dur)
    s.sound("surprised")
    s.lift(+1, 600)
    s.until(dur)


def annoyed(s):
    dur = s.pick(1.8, 2.6, 3.8)
    s.eyes("angry", dur)
    s.sound("annoyed")
    s.lift(+1, 400)                           # puffs up
    s.shake("annoyed")
    s.until(dur)


def huff(s):
    dur = 3.0 * s.T
    s.eyes("huff", dur)
    s.sound("huff")
    s.turn(-1, 250)                           # turns away
    s.until(dur)


def sad(s):
    dur = 5.0 * s.T
    s.eyes("sad", dur)
    s.sound("sad")
    s.lift(-1, 700)
    s.until(dur)


def comfort(s):
    dur = 6.0 * s.T
    s.eyes("comfort", dur)
    s.sound("comfort")
    s.nod(400, times=s.pick(1, 1, 2))         # slow, caring nod
    s.until(dur)


def sleep(s):
    """Goes to sleep and stays asleep until the next key: sleepy eyes, a soft yawn,
    head all the way down (that also re-calibrates the lift height)."""
    s._turn.restore()
    s.player.stop_idle()
    s.parts.eyes.show("sleep", hold=True)
    s.player.play_async("tired", 1)
    if LIFT_ENABLED:
        s._lift.net = 0.0
        s.parts.head.lift_home()
    s.cancel.wait()
    raise Cancelled()


def wake(s):
    """Wakes up: eyes open with a double blink, a hello chirp, head back up to the
    resting height. Then it stays in idle until the next key."""
    s.parts.eyes.show("wake")                 # opens, blinks, then goes to idle by itself
    s.player.rest()
    s.player.play_async("hello", 2)
    s._lift.restore()                         # back up to REST_HEIGHT
    s.wait(3.0)
    s.player.start_idle(gap=IDLE_GAP_TELEOP, first_in=3)
    s.cancel.wait()
    raise Cancelled()


def ack(s):
    s.parts.eyes.blink()
    s.player.rest()
    s.player.play("ack")


SCENES = {
    "idle": idle, "hello": hello, "bye": bye, "yes": yes, "no": no, "think": think,
    "answer": answer, "huh": huh, "listen": listen, "happy": happy, "laugh": laugh,
    "cheer": cheer, "excited": excited, "tired": tired, "tired_mind": tired_mind,
    "ooh": ooh, "shy": shy, "surprised": surprised, "annoyed": annoyed, "huff": huff,
    "sad": sad, "comfort": comfort, "ack": ack, "sleep": sleep, "wake": wake,
}


class Director:
    """Runs one scene at a time. A new scene takes over right away (no waiting), and the
    head's position is tracked across scenes. Whenever a scene finishes on its own, or
    you go to idle or STOP, the head is moved back to where it started."""

    def __init__(self, parts, player):
        self.parts, self.player = parts, player
        self.head_power = 100     # % of normal head speed, for turns AND shakes (teleop n / m)
        self.turn = Axis(parts.head.turn, HEAD_SPEED, HEAD_ENABLED)
        self.lift = LiftAxis(parts.head, LIFT_SPEED, LIFT_ENABLED, REST_HEIGHT)
        if LIFT_ENABLED:
            parts.head.lift_to(REST_HEIGHT)   # first time: goes all the way down, then up to rest
        self._scene = None
        self._thread = None
        self._lock = threading.Lock()
        self.current = None

    def set_head_power(self, delta):
        """Softer / stronger head rotation (turns and shakes), 30-180 % of normal."""
        self.head_power = max(30, min(180, self.head_power + delta))
        self.turn.speed = max(1, min(100, round(HEAD_SPEED * self.head_power / 100)))
        return self.head_power

    def nudge_rest(self, delta):
        """Raise / lower the resting height (teleop [ and ]) and go there."""
        self.lift.rest = max(10, min(100, self.lift.rest + delta))
        self.parts.head.lift_to(self.lift.rest)
        return self.lift.rest

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def play(self, name, level=2, hold=False):
        if name not in SCENES:
            print(f"Scene: unknown scene '{name}'")
            return
        level = max(1, min(3, int(level)))
        with self._lock:
            self._cancel_current(replaced=True)
            if name not in ("idle", "ack"):
                self.player.stop_sound()
            scene = Scene(self.parts, self.player, self.turn, self.lift, level, hold)
            scene.head_power = self.head_power
            t = threading.Thread(target=self._run, args=(name, scene), daemon=True)
            self._scene, self._thread, self.current = scene, t, name
            t.start()

    def stop(self):
        """Stop everything now. The head is then moved back to its start position."""
        with self._lock:
            self.parts.stop_motors()
            self.turn.stopped()
            self.lift.stopped()
            self._cancel_current()
            self.player.stop_idle()
            self.player.stop_sound()
            self.parts.eyes.show("idle")
            self.current = None

    def _cancel_current(self, replaced=False):
        if self._scene:
            self._scene.replaced = replaced
            self._scene.cancel.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4)
        self._scene = self._thread = None

    def _run(self, name, scene):
        try:
            SCENES[name](scene)
        except Cancelled:
            pass
        except Exception as e:                # never let a scene crash the program
            print(f"Scene '{name}' error: {e}")
        finally:
            if not scene.replaced:            # finished, or STOP: head back to start
                self.turn.restore()
                self.lift.restore()
            if self.current == name and self._scene is scene:
                self.current = None
