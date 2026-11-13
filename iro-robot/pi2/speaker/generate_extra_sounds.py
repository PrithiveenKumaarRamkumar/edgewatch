#!/usr/bin/env python3
"""Generate IRO's wake-up greeting and go-to-sleep sounds (noises only, no speech).

Creates (does not touch any other sounds):
  sounds/greet/greet_1..3.wav   cheerful "hel-lo!" after "hey Iro, wake up"
  sounds/sleep/sleep_1..3.wav   soft yawn + falling hum when it goes to sleep

Uses the same building blocks and loudness rules as generate_sounds.py.
Run:  python3 generate_extra_sounds.py
"""
import numpy as np

from generate_sounds import OUT, glide, rest, save, seq, tone, _sigh

VARIANTS = 3
LOUDNESS = {"greet": 0.32, "sleep": 0.28}


def greet(rng):
    """'hel-LO!' (two notes up), a happy trill, then a bright little 'boop'."""
    f = rng.uniform(560, 640)
    hel = glide(f, f * 1.05, 0.14, attack=0.01, release=0.04)
    lo = tone([(0, f * 1.33), (0.5, f * 1.55), (1, f * 1.5)], 0.30,
              vibrato=0.02, vib_rate=9, attack=0.01, release=0.10)
    trill = tone([(0, f * 1.9), (1, f * 2.2)], 0.22, vibrato=0.05, vib_rate=20, release=0.05)
    boop = glide(f * 2.4, f * 3.0, 0.10, timbre="pure", attack=0.005, release=0.04)
    return seq(hel, rest(0.05), lo, rest(0.08), trill, rest(0.04), boop)


def sleep(rng):
    """A soft yawn and a slow falling 'mmm', ending very quietly."""
    f = rng.uniform(700, 760)
    yawn = tone([(0, f), (0.25, f * 1.12), (1, f * 0.62)], 1.2,
                timbre="warm", vibrato=0.015, vib_rate=4, attack=0.08, release=0.30)
    mmm = glide(520, 400, 0.9, timbre="warm", attack=0.10, release=0.45, vol=0.6)
    return seq(yawn, rest(0.12), _sigh(rng, 0.8, 0.8), rest(0.15), mmm)


def main():
    print(f"Generating extra sounds into {OUT}")
    for name, make in (("greet", greet), ("sleep", sleep)):
        for i in range(1, VARIANTS + 1):
            rng = np.random.default_rng(5000 + 100 * len(name) + i)
            save(make(rng), OUT / name / f"{name}_{i}.wav", LOUDNESS[name])
    print("Done.")


if __name__ == "__main__":
    main()
