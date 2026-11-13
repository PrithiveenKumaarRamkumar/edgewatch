#!/usr/bin/env python3
"""IRO main loop: sleeps until you wake it, then listens and reacts to how you feel.

  1. Starts ASLEEP: head goes all the way down (this also calibrates the lift height),
     eyes are sleepy, and it only listens for the wake phrase.
  2. "Hey Iro, wake up": eyes open, head lifts all the way up, and a greeting sound plays.
  3. AWAKE: it keeps listening. When you say how you feel ("today my day was so bad"),
     the emotion bank works out the feeling and IRO plays the matching scene
     (main_scenes.py): happy = head shake, sad = sad then comfort, and so on.
  4. "Go to sleep" / "good night", or 10 minutes of silence: back to sleep.

You can also TYPE while it runs:
  wake / sleep        -> wake it up / put it to sleep
  any sentence        -> pretend you said it (great for testing without the mic)
  eyes <command>      -> send straight to the eyes board,  e.g. eyes EMO:HAPPY:3
  body <command>      -> send straight to the body board,  e.g. body STATUS
  q                   -> quit

Run from this folder:  python3 main_loop.py
"""
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mic"))
for part in ("speaker", "eyes", "wheels", "head"):
    sys.path.insert(0, str(HERE / part))

from emotion_bank import analyze                       # noqa: E402
from eyes import Eyes                                  # noqa: E402
from head import Head                                  # noqa: E402
from listener import Listener                          # noqa: E402
from main_scenes import AWAKE_HEIGHT, FEELING_TO_SCENE, LIFT_FULL_S, MainDirector  # noqa: E402
from scenes import Parts                               # noqa: E402
from sound_player import SoundPlayer                   # noqa: E402
from wheels import Wheels                              # noqa: E402

SLEEP_AFTER_S = 10 * 60        # go back to sleep after this long without hearing you
IDLE_GAP_AWAKE = (15, 40)      # seconds between little idle noises while awake

# The speech model doesn't know "Iro", so accept what it usually hears instead.
NAME_WORDS = {"iro", "iroh", "euro", "euros", "hero", "heroes", "arrow", "arrows", "ero",
              "ira", "era", "error", "aero", "eero", "erro", "iron", "i'll", "eyal"}
NAME_PAIRS = {("i", "row"), ("eye", "row"), ("i", "roll"), ("eye", "roll"), ("i", "know"),
              ("i", "no")}
GREETINGS = {"hey", "hi", "hello", "okay", "ok", "yo"}
WAKE_WORDS = {"wake", "wakeup", "woke", "make", "makeup"}   # the mic often hears "make up"

# While asleep, a second recognizer listens ONLY for these (it can't drift into "makeup").
# Only words the speech model knows can go here, so "Iro" is spelled the ways it hears it.
WAKE_PHRASES = ["hey hero wake up", "hey euro wake up", "hey arrow wake up", "hey i know wake up",
                "hey i row wake up", "hi hero wake up", "hero wake up", "hey wake up", "wake up"]
SLEEP_PHRASES = ("go to sleep", "good night", "goodnight", "sleep now", "time to sleep",
                 "go sleep", "bed time", "bedtime")


def _words(text):
    return re.findall(r"[a-z']+", text.lower())


def is_wake(text):
    """'hey iro wake up' (or what the mic hears for it). Needs 'wake' + a name or greeting."""
    w = _words(text)
    if not set(w) & WAKE_WORDS:
        return False
    if ("make" in w or "woke" in w) and "up" not in w:      # "make" alone isn't "wake up"
        return False
    named = bool(set(w) & NAME_WORDS) or any(p in zip(w, w[1:]) for p in NAME_PAIRS)
    return named or bool(set(w) & GREETINGS)


def is_sleep(text):
    t = " ".join(_words(text))
    return any(p in t for p in SLEEP_PHRASES)


class Iro:
    def __init__(self):
        self.robot = Parts(Eyes(), Wheels(), Head())
        self.player = SoundPlayer(idle_gap=IDLE_GAP_AWAKE)
        self.director = MainDirector(self.robot, self.player)
        self.awake = False
        self.last_heard = time.monotonic()
        self._lock = threading.Lock()

    # ----- states -----

    def go_to_sleep(self, first=False):
        with self._lock:
            if not first and not self.awake:
                return
            self.awake = False
            print("\n== IRO is going to sleep (say 'hey Iro, wake up') ==")
            self.director.stop()                          # stops scene, motors, sounds
            self.player.stop_idle()
            self.robot.eyes.show("sleep", hold=True)
            if not first:
                self.player.play_async("sleep")
            self.robot.head_part.lift_home()              # all the way down = 0% (re-calibrates)

    def wake_up(self):
        with self._lock:
            if self.awake:
                return
            self.awake = True
            self.last_heard = time.monotonic()
            print("\n== IRO is awake ==")
            self.robot.eyes.show("wake")                  # lids open, double blink, then idle
            self.robot.head_part.lift_up()                # all the way up, to the limit
            time.sleep(0.4)
            self.player.play_async("greet")
            self.player.start_idle(gap=IDLE_GAP_AWAKE,
                                   first_in=AWAKE_HEIGHT / 100 * LIFT_FULL_S + 20)

    # ----- what it hears -----

    def heard(self, reading, text):
        """Called by the listener (and for typed sentences)."""
        self.last_heard = time.monotonic()
        if not self.awake:
            if is_wake(text):
                self.wake_up()
            else:
                print("  (asleep - say 'hey Iro, wake up')")
            return
        if is_sleep(text):
            self.go_to_sleep()
            return
        if is_wake(text):                                 # already awake: just say hi
            self.director.play("ack")
            return
        if reading:
            scene = FEELING_TO_SCENE.get(reading.feeling, "ack")
            print(f"  -> you sound {reading.feeling.replace('_', ' ')}: "
                  f"IRO plays {scene} (level {reading.level})")
            self.director.play(scene, reading.level)
        elif not self.director.busy:
            self.director.play("ack")                     # heard you, no clear feeling

    def on_speech(self):
        self.last_heard = time.monotonic()
        self.player.rest()

    def watch_timeout(self):
        while True:
            time.sleep(5)
            if self.awake and time.monotonic() - self.last_heard > SLEEP_AFTER_S:
                print(f"  (nothing heard for {SLEEP_AFTER_S // 60} min)")
                self.go_to_sleep()

    def close(self):
        self.director.stop()
        time.sleep(0.2)
        self.player.close()
        self.robot.stop_motors()


def main():
    iro = Iro()
    iro.go_to_sleep(first=True)

    listener = Listener(on_heard=iro.heard, on_speech=iro.on_speech,
                        is_muted=lambda: iro.player.busy,
                        wake_phrases=WAKE_PHRASES, on_wake=lambda text: iro.wake_up(),
                        wake_active=lambda: not iro.awake)
    listener.start()
    threading.Thread(target=iro.watch_timeout, daemon=True).start()
    print("IRO main loop running. Say 'hey Iro, wake up' (or type 'wake'). q to quit.")

    try:
        while True:
            line = input().strip()
            if not line:
                continue
            low = line.lower()
            if low in ("q", "quit", "exit"):
                break
            if low == "wake":
                iro.wake_up()
                continue
            if low == "sleep":
                iro.go_to_sleep()
                continue
            first, _, rest = line.partition(" ")
            if first.lower() in ("eyes", "body") and rest:
                link = iro.robot.eyes.link if first.lower() == "eyes" else iro.robot.wheels.link
                if not link.send(rest):
                    print(f"  ({first} board not connected)")
                continue
            reading = analyze(line)
            if reading:
                print(f"  (bank: {reading.feeling}, level {reading.level}, cue '{reading.cue}')")
            iro.heard(reading, line)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        listener.stop()
        iro.close()
        print("Bye!")


if __name__ == "__main__":
    main()
