#!/usr/bin/env python3
"""IRO companion mode: listens to you and responds on its own.

  - Idle: little noises now and then, blinking, glancing around.
  - When you say how you feel ("ahh it was such a long day"), the emotion bank works out
    the feeling and its strength, and IRO plays the matching scene (sound + eyes + moves).
  - If it hears you but finds no clear feeling, it just blinks and boops ("I heard you").
  - While you talk, it stays quiet.

You can also TYPE while it runs:
  any sentence        -> pretend you said it (great for testing without the mic)
  eyes <command>      -> send straight to the eyes board,  e.g. eyes LOOK:LEFT
  body <command>      -> send straight to the body board,  e.g. body STOP
  q                   -> quit

Folder layout:
  companion.py  teleop.py  scenes.py  esp_link.py
  eyes/      eyes.py
  wheels/    wheels.py
  head/      head.py
  mic/       listener.py, emotion_bank.py, models/
  speaker/   sound_player.py, generate_sounds.py, sounds/

Run from this folder:  python3 companion.py
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "mic"))
for part in ("speaker", "eyes", "wheels", "head"):
    sys.path.insert(0, str(HERE / part))

from emotion_bank import analyze       # noqa: E402
from listener import Listener          # noqa: E402
from eyes import Eyes                  # noqa: E402
from head import Head                  # noqa: E402
from scenes import Director, Parts     # noqa: E402
from sound_player import SoundPlayer   # noqa: E402
from wheels import Wheels              # noqa: E402


def main():
    robot = Parts(Eyes(), Wheels(), Head())
    player = SoundPlayer(idle_gap=(15, 40))
    director = Director(robot, player)
    robot.eyes.show("idle")
    player.start_idle()

    def react(reading, text):
        if reading:
            print(f"  -> you sound {reading.feeling.replace('_', ' ')}: "
                  f"IRO responds with {reading.scene} (level {reading.level})")
            director.play(reading.scene, reading.level)
        elif not director.busy:
            director.play("ack")      # heard you, no clear feeling

    listener = Listener(on_heard=react, on_speech=player.rest,
                        is_muted=lambda: player.busy)
    listener.start()
    print("IRO companion running. Talk to it, or type a sentence. q to quit.")

    try:
        while True:
            line = input().strip()
            if not line:
                continue
            if line.lower() in ("q", "quit", "exit"):
                break
            first, _, rest = line.partition(" ")
            if first.lower() in ("eyes", "body") and rest:
                link = robot.eyes.link if first.lower() == "eyes" else robot.wheels.link
                if not link.send(rest):
                    print(f"  ({first} board not connected)")
                continue
            reading = analyze(line)
            if reading:
                print(f"  (bank: {reading.feeling}, level {reading.level}, cue '{reading.cue}')")
            react(reading, line)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        listener.stop()
        director.stop()
        time.sleep(0.2)
        player.close()
        robot.stop_motors()
        print("Bye!")


if __name__ == "__main__":
    main()
