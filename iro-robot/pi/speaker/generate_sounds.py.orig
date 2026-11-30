#!/usr/bin/env python3
"""Generate all of IRO's sound effects (noises only, no speech).

Creates:
  sounds/idle/idle_1..3.wav                     little "I'm here" noises
  sounds/ack/ack_1..2.wav                       "I heard you" boop
  sounds/<emotion>/level<L>/<emotion>_L<L>_N.wav   for each emotion, levels 1-3:
      happy       bright rising chirps            (celebrates with you)
      excited     fast trills and a "woo-hoo"     (gets excited with you)
      comfort     warm "it's okay" melody         (comforts you when you're sad)
      tired       long yawn + soft sigh           (body tired: rest up)
      tired_mind  long soft sighs, falling hum    (mentally drained: take a break)
  Level 1 = short and soft, 2 = normal, 3 = longer and bigger.

Run:  python3 generate_sounds.py
Re-running overwrites the files. Fixed seeds = the same sounds every run.
If you had an old sounds/sad folder, you can delete it (it's now sounds/comfort).
"""
import wave
from pathlib import Path

import numpy as np

SR = 48000            # sample rate (Hz)
VARIANTS = 3          # versions of each sound, so it never repeats exactly
OUT = Path(__file__).parent / "sounds"

# Loudness. Sounds are matched by how loud they FEEL (average level), not just their
# peak, so soft sounds like comfort and tired aren't drowned out by the chirpy ones.
# Lower these if your small speakers crackle.
LOUDNESS = {"happy": 0.34, "excited": 0.34, "comfort": 0.32, "tired": 0.32,
            "tired_mind": 0.32, "idle": 0.26, "ack": 0.24}
LEVEL_VOLUME = {1: 0.85, 2: 0.95, 3: 1.00}

# Small speakers can't play low notes, so gentle sounds stay above this pitch (Hz).
LOWEST_HZ = 380


# ---------- Building blocks ----------

def envelope(n, attack, release):
    """Fade in/out so sounds don't click."""
    env = np.ones(n)
    a = min(int(SR * attack), n // 2)
    r = min(int(SR * release), n // 2)
    if a > 0:
        env[:a] = np.linspace(0.0, 1.0, a)
    if r > 0:
        env[-r:] = np.linspace(1.0, 0.0, r)
    return env


def tone(curve, dur, timbre="bright", vibrato=0.0, vib_rate=6.0,
         attack=0.01, release=0.03, vol=1.0):
    """A smooth pitch sweep. curve = [(time_fraction, Hz), ...]"""
    n = int(SR * dur)
    t = np.arange(n) / SR
    times = np.array([p[0] for p in curve]) * dur
    log_f = np.log([p[1] for p in curve])
    freq = np.exp(np.interp(t, times, log_f))
    if vibrato:
        freq = freq * (1.0 + vibrato * np.sin(2 * np.pi * vib_rate * t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    if timbre == "bright":
        sig = np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    elif timbre == "warm":   # soft, but with enough overtones to carry on small speakers
        sig = np.sin(phase) + 0.30 * np.sin(2 * phase) + 0.10 * np.sin(3 * phase)
    else:
        sig = np.sin(phase)
    return vol * sig * envelope(n, attack, release)


def glide(f0, f1, dur, **kw):
    return tone([(0, f0), (1, f1)], dur, **kw)


def rest(dur):
    return np.zeros(int(SR * dur))


def breath(dur, rng, vol=0.3):
    """Soft airy noise, used for sighs."""
    n = int(SR * dur)
    noise = rng.standard_normal(n)
    k = np.ones(10) / 10       # light muffling: airy, but still audible on small speakers
    noise = np.convolve(np.convolve(noise, k, mode="same"), k, mode="same")
    noise /= np.max(np.abs(noise)) + 1e-9
    hump = np.sin(np.pi * np.arange(n) / n)
    return vol * noise * hump


def seq(*parts):
    return np.concatenate(parts)


def chirp_run(rng, base, count, step=0.12, length=(0.06, 0.09), gap=(0.025, 0.045)):
    """A run of short climbing chirps."""
    parts = []
    for i in range(count):
        f0 = base * (1 + step * i) * rng.uniform(0.95, 1.05)
        parts += [glide(f0, f0 * rng.uniform(1.3, 1.6), rng.uniform(*length),
                        attack=0.005, release=0.02),
                  rest(rng.uniform(*gap))]
    return parts


# ---------- Emotion sounds ----------

def happy(rng, level):
    base = rng.uniform(850, 1050)
    if level == 1:     # "bee-boop!" small and sweet
        return seq(*chirp_run(rng, base, 2),
                   glide(base * 1.3, base * 1.7, 0.12))
    if level == 2:     # "bee-dee-dee-boop!"
        return seq(*chirp_run(rng, base, int(rng.integers(3, 5))),
                   glide(base * 1.4, base * 2.5, 0.16, vibrato=0.02, vib_rate=14))
    # level 3: two climbing runs, a trill, and a big finish
    parts = chirp_run(rng, base, 4) + [rest(0.05)] + chirp_run(rng, base * 1.15, 4, step=0.15)
    trill = tone([(0, base * 1.8), (1, base * 2.0)], 0.30, vibrato=0.06, vib_rate=22)
    finale = glide(base * 1.5, base * 2.8, 0.25, vibrato=0.03, vib_rate=14, release=0.08)
    return seq(*parts, trill, rest(0.04), finale)


def excited(rng, level):
    base = rng.uniform(700, 850)
    def trill_up(f0, f1, dur):
        return tone([(0, f0), (1, f1)], dur, vibrato=0.07, vib_rate=26, release=0.04)
    if level == 1:     # quick rising trill
        return trill_up(base, base * 2.0, 0.30)
    if level == 2:     # fast up-arpeggio twice, then "woo!"
        parts = []
        for rep in range(2):
            for i in range(4):
                f = base * (1.0, 1.26, 1.5, 2.0)[i] * (1 + 0.06 * rep)
                parts += [glide(f, f * 1.1, 0.055, attack=0.003, release=0.015), rest(0.018)]
            parts.append(rest(0.05))
        parts.append(tone([(0, base * 1.2), (0.7, base * 2.6), (1, base * 2.4)], 0.30,
                          vibrato=0.02, vib_rate=12))
        return seq(*parts)
    # level 3: bubbly burble, siren "woo-hoo!", sparkle
    parts = []
    for _ in range(8):
        f = rng.uniform(base * 1.2, base * 2.4)
        parts += [glide(f, f * rng.uniform(0.8, 1.3), 0.045, attack=0.003, release=0.012),
                  rest(0.015)]
    woo = tone([(0, base), (0.6, base * 2.4), (1, base * 2.2)], 0.32, vibrato=0.02, vib_rate=10)
    hoo = tone([(0, base * 1.3), (0.7, base * 3.0), (1, base * 2.8)], 0.38, vibrato=0.03,
               vib_rate=12)
    sparkle = [glide(f, f * 1.05, 0.04, timbre="pure", attack=0.002, release=0.02)
               for f in (base * 3.0, base * 3.6, base * 4.2)]
    return seq(*parts, rest(0.05), woo, rest(0.05), hoo, rest(0.04),
               sparkle[0], rest(0.02), sparkle[1], rest(0.02), sparkle[2])


def comfort(rng, level):
    """Comforting melody, like 'it's o-kay' / 'I'm here'. Warm, gentle, reassuring."""
    f = rng.uniform(600, 660)
    soft = dict(timbre="warm", vibrato=0.012, vib_rate=5)
    if level == 1:     # one gentle "hmm?" that lifts
        return glide(f * 0.92, f * 1.06, 0.50, attack=0.06, release=0.18, **soft)
    its = glide(f, f * 1.04, 0.22, attack=0.05, release=0.06, **soft)            # "it's"
    o = glide(f * 1.04, f * 0.86, 0.40, attack=0.04, release=0.08, **soft)       # "o-"
    kay = tone([(0, f * 0.86), (0.6, f * 1.10), (1, f * 1.05)], 0.55,
               attack=0.05, release=0.22, **soft)                                 # "kay"
    if level == 2:
        return seq(its, rest(0.05), o, rest(0.04), kay)
    # level 3: "it's o-kay ... I'm here" - slower, with a second warm phrase
    here = tone([(0, f * 0.95), (0.5, f * 1.25), (1, f * 1.18)], 0.75,
                attack=0.08, release=0.30, **soft)
    hum = glide(f * 1.18, f * 1.0, 0.45, attack=0.05, release=0.25, vol=0.7, **soft)
    return seq(its, rest(0.06), o, rest(0.05), kay, rest(0.25), here, rest(0.05), hum)


def _sigh(rng, dur, vol=1.0):
    """A soft breathy sigh with a gentle falling tone inside it."""
    return (breath(dur, rng, vol=0.45 * vol)
            + glide(560, 430, dur, timbre="warm", attack=0.12, release=0.35, vol=0.45 * vol))


def tired(rng, level):
    """Body tired: a yawn and a sigh. Bigger levels = longer, deeper yawn."""
    f = rng.uniform(820, 900)
    yawn_len = {1: 0.9, 2: rng.uniform(1.3, 1.5), 3: 1.9}[level]
    low = max(LOWEST_HZ, f * {1: 0.60, 2: 0.52, 3: 0.48}[level])
    yawn = tone([(0, f), (0.2, f * 1.15), (1, low)], yawn_len,
                timbre="warm", vibrato=0.015, vib_rate=4, attack=0.06, release=0.30)
    if level == 1:
        return yawn
    if level == 2:
        return seq(yawn, rest(0.12), _sigh(rng, 0.7))
    mm = glide(520, 470, 0.40, timbre="warm", attack=0.06, release=0.18, vol=0.7)  # sleepy "mm"
    return seq(yawn, rest(0.15), _sigh(rng, 0.9), rest(0.20), mm)


def tired_mind(rng, level):
    """Mentally drained: soft sighs and a gentle falling hum ('take a break')."""
    hum_f = rng.uniform(600, 650)
    hum = glide(hum_f, hum_f * 0.78, 0.70, timbre="warm", vibrato=0.01, vib_rate=4,
                attack=0.10, release=0.25, vol=0.8)
    if level == 1:
        return _sigh(rng, 0.8)
    if level == 2:
        return seq(_sigh(rng, 1.0), rest(0.10), hum)
    lift = glide(hum_f * 0.78, hum_f * 0.98, 0.55, timbre="warm", attack=0.08,
                 release=0.25, vol=0.75)                       # "...but it's okay"
    return seq(_sigh(rng, 1.2), rest(0.15), hum, rest(0.10), _sigh(rng, 0.9, 0.85),
               rest(0.10), lift)


EMOTIONS = {"happy": happy, "excited": excited, "comfort": comfort,
            "tired": tired, "tired_mind": tired_mind}


# ---------- Idle and "I heard you" ----------

def idle(rng, variant):
    kind = variant % 3
    if kind == 0:                                   # "boop-beep?" rising question
        f = rng.uniform(460, 540)
        return seq(glide(f, f * 0.95, 0.12, attack=0.01, release=0.04), rest(0.06),
                   glide(f * 1.4, f * 2.1, 0.15, attack=0.01, release=0.05))
    if kind == 1:                                   # happy little burble
        parts = []
        for _ in range(int(rng.integers(3, 6))):
            f0 = rng.uniform(600, 1400)
            parts += [glide(f0, f0 * rng.uniform(0.85, 1.25), rng.uniform(0.05, 0.09),
                            attack=0.005, release=0.02),
                      rest(rng.uniform(0.02, 0.05))]
        return seq(*parts)
    f = rng.uniform(520, 580)                       # soft curious "hmm?"
    return glide(f, f * 1.5, 0.28, timbre="warm", vibrato=0.02, vib_rate=7,
                 attack=0.04, release=0.08)


def ack(rng):
    f = rng.uniform(600, 680)
    return seq(glide(f, f * 1.05, 0.06, attack=0.005, release=0.02), rest(0.04),
               glide(f * 1.25, f * 1.6, 0.09, attack=0.005, release=0.03))


# ---------- Saving ----------

def save(sig, path, loudness):
    """Scale to the wanted loudness, with a soft limiter so peaks never clip."""
    sig = sig / (np.sqrt(np.mean(sig ** 2)) + 1e-9) * loudness
    drive = 1.2
    sig = np.tanh(sig * drive) / np.tanh(drive)         # gentle limiting near full scale
    sig = sig / max(1.0, np.max(np.abs(sig)) / 0.98)
    sig = seq(rest(0.05), sig, rest(0.05))
    pcm = (sig * 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])            # same sound on both speakers
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(stereo.tobytes())
    print(f"  {path.relative_to(OUT.parent)}  ({len(sig) / SR:.2f}s)")


def main():
    print(f"Generating sounds into {OUT}")
    for i in range(1, VARIANTS + 1):
        rng = np.random.default_rng(i)
        save(idle(rng, i - 1), OUT / "idle" / f"idle_{i}.wav", LOUDNESS["idle"])
    for i in range(1, 3):
        rng = np.random.default_rng(100 + i)
        save(ack(rng), OUT / "ack" / f"ack_{i}.wav", LOUDNESS["ack"])
    for name, make in EMOTIONS.items():
        for level in (1, 2, 3):
            for i in range(1, VARIANTS + 1):
                rng = np.random.default_rng(1000 * level + i)
                path = OUT / name / f"level{level}" / f"{name}_L{level}_{i}.wav"
                save(make(rng, level), path, LOUDNESS[name] * LEVEL_VOLUME[level])
    print("Done.")


if __name__ == "__main__":
    main()
