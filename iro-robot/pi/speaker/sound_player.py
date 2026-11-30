#!/usr/bin/env python3
"""IRO's voice (noises only).

  player.play("comfort", level=3) play one sound (blocks until it ends)
  player.start_idle()             idle noises on their own, in rotation
  player.stop_idle()
  player.rest()                   push the next idle noise further away
  player.stop_sound()             cut off whatever is playing now
  player.busy                     True while a sound plays (the mic ignores it)

Test on its own:  python3 sound_player.py
"""
import random
import subprocess
import threading
import time
from pathlib import Path

SOUNDS = Path(__file__).parent / "sounds"
AUDIO_DEVICE = "plughw:CARD=sndrpigooglevoi,DEV=0"   # speakers + mic card (see `aplay -l`)
CATEGORIES = ("idle", "ack", "happy", "excited", "comfort", "tired", "tired_mind",
              "hello", "bye", "yes", "no", "think", "answer", "huh", "listen", "laugh",
              "cheer", "ooh", "shy", "surprised", "annoyed", "huff", "sad")
VOLUME = 0.6          # 1.0 = as recorded. Lower = quieter (the .wav files are not changed)


class SoundPlayer:
    def __init__(self, idle_gap=(15, 40), rest_s=20):
        """idle_gap: seconds between idle noises (min, max). rest_s: extra quiet after rest()."""
        self.idle_gap = idle_gap
        self.rest_s = rest_s
        self.busy = False
        self._lock = threading.Lock()        # one sound at a time
        self._proc = None
        self._last = {}                      # last file per folder, to avoid repeats
        self._idle_on = False
        self._idle_index = 0
        self._next_idle = 0.0
        self._stop = threading.Event()
        threading.Thread(target=self._idle_loop, daemon=True).start()

    # ----- playing -----

    def play(self, category, level=None):
        """Play one sound from sounds/<category>/level<N>/ (or sounds/<category>/)."""
        folder = SOUNDS / category
        if level is not None and (folder / f"level{level}").is_dir():
            folder = folder / f"level{level}"
        files = sorted(folder.glob("*.wav"))
        if not files:
            print(f"Sound: nothing in {folder}. Run generate_sounds.py first.")
            return
        choices = [f for f in files if f != self._last.get(folder)] or files
        path = random.choice(choices)
        self._last[folder] = path
        self._aplay(path)

    def play_async(self, category, level=None):
        threading.Thread(target=self.play, args=(category, level), daemon=True).start()

    def stop_sound(self):
        proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()

    # ----- idle noises -----

    def start_idle(self, gap=None, first_in=None):
        """Idle noises play on their own (idle_1, idle_2, idle_3, idle_1...)."""
        if gap:
            self.idle_gap = gap
        self._idle_on = True
        self._next_idle = time.monotonic() + (first_in if first_in is not None
                                              else random.uniform(*self.idle_gap))

    def stop_idle(self):
        self._idle_on = False

    def rest(self):
        """Stay quiet for a while (called when the user speaks or the robot reacts)."""
        self._next_idle = time.monotonic() + self.rest_s + random.uniform(*self.idle_gap)

    def close(self):
        self._stop.set()
        self.stop_sound()

    # ----- internals -----

    def _aplay(self, path):
        with self._lock:
            self.busy = True
            try:
                data = _scaled_wav(path, VOLUME)
                if data is None:
                    self._proc = subprocess.Popen(["aplay", "-q", "-D", AUDIO_DEVICE, str(path)])
                    self._proc.wait()
                else:
                    self._proc = subprocess.Popen(["aplay", "-q", "-D", AUDIO_DEVICE, "-"],
                                                  stdin=subprocess.PIPE)
                    self._proc.communicate(data)
            except FileNotFoundError:
                print("Sound: 'aplay' not found (are you on the Pi?)")
            finally:
                self._proc = None
                self.busy = False

    def _idle_loop(self):
        while not self._stop.is_set():
            if self._idle_on and not self.busy and time.monotonic() >= self._next_idle:
                files = sorted((SOUNDS / "idle").glob("*.wav"))
                if files:
                    path = files[self._idle_index % len(files)]
                    self._idle_index += 1
                    self._aplay(path)
                self._next_idle = time.monotonic() + random.uniform(*self.idle_gap)
            time.sleep(0.2)


def _scaled_wav(path, volume):
    """The wav file with its samples scaled by volume (None = play the file as-is)."""
    if volume >= 0.999:
        return None
    try:
        import io
        import wave
        import numpy as np
        with wave.open(str(path), "rb") as w:
            params = w.getparams()
            frames = w.readframes(w.getnframes())
        if params.sampwidth != 2:
            return None
        pcm = (np.frombuffer(frames, dtype=np.int16).astype(np.float32) * volume).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as out:
            out.setparams(params)
            out.writeframes(pcm.tobytes())
        return buf.getvalue()
    except Exception:
        return None


def main():
    player = SoundPlayer(idle_gap=(5, 10))
    player.start_idle(first_in=1)
    print("Idle noises are playing on their own.")
    print("Type a sound and level, e.g.  happy 3   sad 1   excited   ack   (q to quit)")
    try:
        while True:
            parts = input("> ").strip().lower().split()
            if not parts:
                continue
            if parts[0] in ("q", "quit", "exit"):
                break
            if parts[0] not in CATEGORIES:
                print("Sounds:", ", ".join(CATEGORIES))
                continue
            level = int(parts[1]) if len(parts) > 1 and parts[1] in ("1", "2", "3") else 2
            player.rest()
            player.play(parts[0], level)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        player.close()


if __name__ == "__main__":
    main()
