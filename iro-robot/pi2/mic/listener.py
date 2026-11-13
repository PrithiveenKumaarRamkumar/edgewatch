#!/usr/bin/env python3
"""IRO's ears: listens through the INMP441 mic and understands full sentences, offline (Vosk).

Every sentence said near the robot goes to the emotion bank (emotion_bank.py), which
works out the feeling and how strong it is. Then on_heard(reading, text) is called:
  reading = Reading(feeling, scene, level, cue, text)   if a feeling was found
  reading = None                                         if it heard you but found none

Background voices are ignored using:
  1. LOUDNESS: speech must be louder than MIN_LEVEL (someone close by)
  2. CONFIDENCE: Vosk must be confident about the words that decided the feeling
  3. COOLDOWN: no new reaction within REACT_COOLDOWN_S

Run on its own to test and tune (no sounds):  python3 listener.py
"""
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from vosk import KaldiRecognizer, Model, SetLogLevel

from emotion_bank import analyze

MIC_DEVICE = "plughw:CARD=sndrpigooglevoi,DEV=0"
RATE = 16000              # Vosk works best at 16 kHz
CHUNK_FRAMES = 4000       # 0.25 s of audio per read
MIC_CHANNEL = 0           # L/R pin to GND = left channel (0). Try 1 if nothing is heard.
MIC_GAIN = 8.0            # the INMP441 is quiet; raise if words are missed, lower if it distorts
MODEL_DIR = Path(__file__).parent / "models" / "vosk-model-small-en-us-0.15"

# ---- Tuning ----
MIN_LEVEL = 1500          # loudness needed to count as "talking to the robot"
LOUD_FACTOR = 1.6         # this many times YOUR usual loudness counts as "said loudly" (+1 level)
LOUD_AFTER = 3            # learn your usual loudness from this many sentences first
MIN_CONFIDENCE = 0.60     # 0..1, how sure Vosk must be about the deciding words
REACT_COOLDOWN_S = 4.0    # ignore new feelings for this long after reacting
MUTE_TAIL_S = 0.6         # keep ignoring the mic this long after the robot's own sound ends


class Listener:
    def __init__(self, on_heard, on_speech=None, is_muted=lambda: False,
                 wake_phrases=None, on_wake=None, wake_active=lambda: False):
        """
        on_heard(reading, text): called for each sentence said near the robot
        on_speech():             called whenever the user says anything near the robot
        is_muted():              True while the robot makes a sound (so it ignores itself)

        Optional wake phrase listening (used by main_loop.py):
        wake_phrases:  list of phrases, e.g. ["hey hero wake up", "wake up"]. A second
                       recognizer can ONLY choose between these (or "not a wake phrase"),
                       so it's far more reliable than free speech for words it doesn't know.
        on_wake(text): called when one is heard (only while wake_active() is True)
        """
        if not MODEL_DIR.exists():
            raise SystemExit(f"Vosk model not found at {MODEL_DIR}\n"
                             "Download it first (see the setup steps).")
        SetLogLevel(-1)
        model = Model(str(MODEL_DIR))
        self.recognizer = KaldiRecognizer(model, RATE)   # full sentences
        self.recognizer.SetWords(True)       # confidence for each word
        self.wake_recognizer = None
        if wake_phrases:
            grammar = json.dumps(list(wake_phrases) + ["[unk]"])
            self.wake_recognizer = KaldiRecognizer(model, RATE, grammar)
        self.on_wake = on_wake
        self.wake_active = wake_active
        self._wake_peak = 0.0
        self.on_heard = on_heard
        self.on_speech = on_speech
        self.is_muted = is_muted
        self._stop = threading.Event()
        self._proc = None
        self._peak = 0.0
        self._mute_until = 0.0
        self._last_reaction = 0.0
        self._voice = None          # your usual speaking loudness (learned as you talk)
        self._heard = 0

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()

    def _run(self):
        cmd = ["arecord", "-q", "-D", MIC_DEVICE, "-f", "S16_LE", "-r", str(RATE),
               "-c", "2", "-t", "raw"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        bytes_per_read = CHUNK_FRAMES * 2 * 2   # frames x 2 channels x 2 bytes
        print("Listening...")

        while not self._stop.is_set():
            data = self._proc.stdout.read(bytes_per_read)
            if not data:
                print("Mic stream ended. Is the mic card busy or missing?")
                break

            frames = np.frombuffer(data, dtype=np.int16)
            frames = frames[: len(frames) // 2 * 2].reshape(-1, 2)
            mono = frames[:, MIC_CHANNEL].astype(np.float32)

            now = time.monotonic()
            if self.is_muted():
                self._mute_until = now + MUTE_TAIL_S
            if now < self._mute_until:
                mono[:] = 0.0                     # robot is (or just was) making noise
            else:
                mono = np.clip(mono * MIC_GAIN, -32768, 32767)

            level = float(np.sqrt(np.mean(mono ** 2)))
            self._peak = max(self._peak, level)

            if self.wake_recognizer and self.wake_active():
                self._check_wake(mono.astype(np.int16).tobytes(), level)

            if self.recognizer.AcceptWaveform(mono.astype(np.int16).tobytes()):
                result = json.loads(self.recognizer.Result())
                peak, self._peak = self._peak, 0.0
                if result.get("text", "").strip():
                    self._handle(result, peak)

    def _check_wake(self, audio, level):
        self._wake_peak = max(self._wake_peak, level)
        if not self.wake_recognizer.AcceptWaveform(audio):
            return
        text = json.loads(self.wake_recognizer.Result()).get("text", "").strip()
        peak, self._wake_peak = self._wake_peak, 0.0
        if text and text != "[unk]" and peak >= MIN_LEVEL and self.on_wake:
            print(f"Wake phrase: {text}  (level {peak:.0f})")
            self.on_wake(text)

    def _handle(self, result, peak):
        text = result.get("text", "").strip()
        if peak < MIN_LEVEL:
            print(f"  (ignored, too quiet: '{text}'  level {peak:.0f})")
            return

        print(f"Heard: {text}  (level {peak:.0f})")
        if self.on_speech:
            self.on_speech()

        # "loud" means louder than YOUR normal voice, not just above the threshold
        loud = (self._heard >= LOUD_AFTER and self._voice is not None
                and peak >= self._voice * LOUD_FACTOR)
        self._voice = peak if self._voice is None else 0.8 * self._voice + 0.2 * peak
        self._heard += 1
        if loud:
            print("  (said loudly: +1 level)")

        word_conf = [(w.get("word", ""), w.get("conf", 0.0)) for w in result.get("result", [])]
        reading = analyze(text, loud=loud, word_conf=word_conf, min_conf=MIN_CONFIDENCE)

        if reading:
            now = time.monotonic()
            if now - self._last_reaction < REACT_COOLDOWN_S:
                print("  (cooling down, not reacting again yet)")
                return
            self._last_reaction = now
            print(f"  -> {reading.feeling} (level {reading.level}, cue '{reading.cue}')")
        self.on_heard(reading, text)


def main():
    def show(reading, text):
        if not reading:
            print("  (no clear feeling: robot would just acknowledge)")

    listener = Listener(on_heard=show)
    listener.start()
    print("Talk to it, e.g. 'ahh it was such a long day'. Ctrl+C to quit.")
    print(f"Speech quieter than level {MIN_LEVEL} is ignored.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        listener.stop()


if __name__ == "__main__":
    main()
