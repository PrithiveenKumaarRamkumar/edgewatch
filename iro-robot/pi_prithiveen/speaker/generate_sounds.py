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
    conversation sounds (IRO's own language, no words):
      hello bye yes no think answer huh listen laugh cheer ooh shy surprised
      annoyed huff sad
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
            "tired_mind": 0.32, "idle": 0.26, "ack": 0.24,
            "hello": 0.34, "bye": 0.32, "yes": 0.32, "no": 0.32, "think": 0.30,
            "answer": 0.32, "huh": 0.32, "listen": 0.26, "laugh": 0.32, "cheer": 0.36,
            "ooh": 0.32, "shy": 0.30, "surprised": 0.34, "annoyed": 0.34, "huff": 0.32,
            "sad": 0.30}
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
    elif timbre == "buzzy":  # grumpy, a bit nasal
        sig = (np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.33 * np.sin(3 * phase)
               + 0.20 * np.sin(5 * phase))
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


# ---------- Conversation sounds ----------

def babble(rng, dur, lo, hi, timbre="bright", syl=(0.06, 0.13), gap=(0.02, 0.06),
           fall_bias=0.0):
    """Robot 'talking': a stream of little pitched syllables, like R2-D2."""
    parts, t = [], 0.0
    f = rng.uniform(lo, hi)
    while t < dur:
        d = rng.uniform(*syl)
        f = float(np.clip(f * rng.uniform(0.8, 1.25), lo, hi))
        bend = rng.uniform(0.85, 1.2) - fall_bias
        parts += [glide(f, max(LOWEST_HZ, f * bend), d, timbre=timbre,
                        attack=0.004, release=0.02)]
        g = rng.uniform(*gap) * (3 if rng.random() < 0.15 else 1)   # little pauses
        parts.append(rest(g))
        t += d + g
    return seq(*parts)


def hello(rng, level):
    f = rng.uniform(780, 860)
    if level == 1:                                        # "hi!"
        return glide(f * 0.9, f * 1.4, 0.18, release=0.05)
    hel = glide(f, f * 1.05, 0.12, attack=0.005, release=0.03)
    lo = tone([(0, f * 1.25), (0.7, f * 1.6), (1, f * 1.55)], 0.24, vibrato=0.02, vib_rate=12)
    if level == 2:                                        # "hel-lo!"
        return seq(hel, rest(0.04), lo)
    trill = tone([(0, f * 1.6), (1, f * 1.8)], 0.22, vibrato=0.06, vib_rate=22)
    return seq(hel, rest(0.04), lo, rest(0.03), trill)    # "hel-lo-oo!"


def bye(rng, level):
    f = rng.uniform(950, 1050)
    by1 = glide(f, f * 0.9, 0.14, release=0.04)
    by2 = glide(f * 0.88, f * 0.65, 0.24, release=0.08)
    if level == 1:
        return glide(f, f * 0.72, 0.25, release=0.08)     # "bye"
    if level == 2:
        return seq(by1, rest(0.05), by2)                  # "bye-bye"
    boop = glide(f * 0.7, f * 0.75, 0.10, timbre="warm", release=0.04)
    return seq(by1, rest(0.06), by2, rest(0.12), boop)    # "bye-bye... boop"


def yes(rng, level):
    f = rng.uniform(620, 680)
    uh = glide(f, f * 1.02, 0.10, attack=0.005, release=0.03)
    huh = glide(f * 1.3, f * 1.5, 0.15, attack=0.005, release=0.05)
    if level == 1:
        return glide(f, f * 1.35, 0.16, release=0.05)     # "mm!"
    if level == 2:
        return seq(uh, rest(0.05), huh)                   # "uh-huh!"
    return seq(uh, rest(0.04), huh, rest(0.04), glide(f * 1.5, f * 1.8, 0.12))


def no(rng, level):
    f = rng.uniform(720, 780)
    uh1 = glide(f, f * 0.95, 0.12, timbre="buzzy", attack=0.005, release=0.03)
    uh2 = glide(f * 0.80, f * 0.68, 0.18, timbre="buzzy", attack=0.005, release=0.05)
    if level == 1:
        return glide(f, f * 0.7, 0.18, timbre="buzzy", release=0.05)   # "nuh"
    if level == 2:
        return seq(uh1, rest(0.06), uh2)                  # "uh-uh"
    uh3 = glide(f * 0.66, max(LOWEST_HZ, f * 0.55), 0.22, timbre="buzzy", release=0.06)
    return seq(uh1, rest(0.05), uh2, rest(0.05), uh3)     # "uh-uh-UH"


def think(rng, level):
    f = rng.uniform(580, 620)
    dur = {1: 0.8, 2: 1.4, 3: 2.2}[level]
    pts = [(i / 6, f * rng.uniform(0.96, 1.04)) for i in range(7)]
    hmm = tone(pts, dur, timbre="warm", vibrato=0.015, vib_rate=3, attack=0.08, release=0.15)
    if level == 1:
        return hmm
    return seq(hmm, rest(0.10), glide(f * 1.05, f * 1.3, 0.14, timbre="warm"))  # "...hm?"


def answer(rng, level):
    return babble(rng, {1: 1.3, 2: 2.3, 3: 3.3}[level], 650, 1350)


def huh(rng, level):
    f = rng.uniform(520, 580)
    q = tone([(0, f), (0.5, f * 1.1), (1, f * 1.8)], 0.30, attack=0.01, release=0.06)
    if level == 1:
        return tone([(0, f), (1, f * 1.5)], 0.20, release=0.05)
    if level == 2:
        return q                                          # "huh?"
    wha = glide(f * 1.2, f, 0.12, attack=0.005, release=0.03)
    return seq(wha, rest(0.05), q, rest(0.12), tone([(0, f * 1.1), (1, f * 2.0)], 0.28))


def listen(rng, level):
    f = rng.uniform(580, 620)
    mm = glide(f, f * 1.03, 0.16, timbre="warm", attack=0.03, release=0.05)
    hmm = glide(f * 0.88, f * 1.08, 0.22, timbre="warm", attack=0.03, release=0.08)
    if level == 1:
        return mm                                         # "mm"
    return seq(mm, rest(0.06), hmm)                       # "mm-hmm"


def laugh(rng, level):
    n = {1: 5, 2: 8, 3: 12}[level]
    base = rng.uniform(1000, 1150)
    parts = []
    for i in range(n):
        f = base * (1 - 0.02 * i) * (1.12 if i % 2 else 1.0)
        parts += [glide(f, f * 1.15, 0.05, attack=0.003, release=0.015), rest(0.04)]
    return seq(*parts)                                    # "hee-hee-hee"


def cheer(rng, level):
    f = rng.uniform(600, 680)
    yay = tone([(0, f), (0.6, f * 2.3), (1, f * 2.2)], 0.40, vibrato=0.03, vib_rate=12,
               release=0.10)
    if level == 1:
        return yay
    sparkle = seq(*[seq(glide(x, x * 1.05, 0.04, timbre="pure", attack=0.002, release=0.02),
                        rest(0.02)) for x in (f * 3.0, f * 3.5, f * 4.0)])
    if level == 2:
        return seq(yay, rest(0.04), sparkle)              # "yaaay!" + sparkle
    chirps = seq(*chirp_run(rng, f * 1.5, 5, step=0.1))
    return seq(chirps, rest(0.05), yay, rest(0.04), sparkle, rest(0.05),
               tone([(0, f * 1.2), (0.6, f * 2.6), (1, f * 2.5)], 0.40, vibrato=0.03,
                    vib_rate=12))


def ooh(rng, level):
    f = rng.uniform(600, 650)
    oo = tone([(0, f), (0.4, f * 1.6), (1, f * 1.4)], {1: 0.45, 2: 0.70, 3: 0.70}[level],
              timbre="warm", vibrato=0.02, vib_rate=6, attack=0.05, release=0.15)
    if level < 3:
        return oo                                         # "ooooh!"
    whistle1 = glide(f * 1.5, f * 2.8, 0.22, timbre="pure", attack=0.02, release=0.03)
    whistle2 = tone([(0, f * 2.0), (0.35, f * 1.4), (1, f * 2.6)], 0.45, timbre="pure",
                    attack=0.02, release=0.10)
    return seq(oo, rest(0.10), whistle1, rest(0.06), whistle2)   # "ooh! fwee-fwoo!"


def shy(rng, level):
    f = rng.uniform(680, 720)
    aww = tone([(0, f), (0.4, f * 1.05), (1, f * 0.82)], {1: 0.45, 2: 0.55, 3: 0.75}[level],
               timbre="warm", vibrato=0.02, vib_rate=6, attack=0.05, release=0.15)
    if level == 1:
        return aww                                        # "aww"
    gig = [seq(glide(g, g * 1.12, 0.045, attack=0.003, release=0.015), rest(0.035))
           for g in (f * 1.5, f * 1.6, f * 1.45)]
    return seq(aww, rest(0.08), *gig[:{2: 2, 3: 3}[level]])   # "aww... hee-hee"


def surprised(rng, level):
    f = rng.uniform(480, 540)
    if level == 1:
        return glide(f * 1.2, f * 2.0, 0.14, release=0.04)   # "oh!"
    whoa = tone([(0, f), (0.35, f * 2.5), (1, f * 1.8)], 0.40, vibrato=0.02, vib_rate=10,
                release=0.10)
    if level == 2:
        return whoa                                       # "whoa!"
    return seq(whoa, rest(0.06), tone([(0, f * 1.4), (0.35, f * 3.0), (1, f * 2.3)], 0.45,
                                      vibrato=0.03, vib_rate=10, release=0.12))


def huff(rng, level):
    def hmph():
        return seq(breath(0.08, rng, vol=0.5),
                   glide(700, 460, 0.18, timbre="buzzy", attack=0.005, release=0.06))
    if level == 1:
        return glide(650, 470, 0.14, timbre="buzzy", release=0.05)
    if level == 2:
        return hmph()                                     # "hmph!"
    return seq(hmph(), rest(0.25), hmph())                # "hmph! ...hmph!"


def annoyed(rng, level):
    grumble = babble(rng, {1: 0.9, 2: 1.6, 3: 2.4}[level], 420, 820, timbre="buzzy",
                     syl=(0.05, 0.10), gap=(0.015, 0.04), fall_bias=0.12)
    if level < 3:
        return grumble
    return seq(grumble, rest(0.15), huff(rng, 2))


def sad(rng, level):
    """IRO's own sadness: a small whimper (for when someone is mean to it)."""
    def whimper(f, d):
        return tone([(0, f), (0.3, f * 1.05), (1, f * 0.70)], d, timbre="warm",
                    vibrato=0.03, vib_rate=7, attack=0.04, release=0.15)
    f = rng.uniform(740, 800)
    if level == 1:
        return whimper(f, 0.55)
    parts = [whimper(f, 0.55), rest(0.12), whimper(f * 0.92, 0.65)]
    if level == 3:
        parts += [rest(0.15), whimper(f * 0.85, 0.8), rest(0.10), breath(0.12, rng, vol=0.4)]
    return seq(*parts)


EMOTIONS = {"happy": happy, "excited": excited, "comfort": comfort,
            "tired": tired, "tired_mind": tired_mind,
            "hello": hello, "bye": bye, "yes": yes, "no": no, "think": think,
            "answer": answer, "huh": huh, "listen": listen, "laugh": laugh,
            "cheer": cheer, "ooh": ooh, "shy": shy, "surprised": surprised,
            "annoyed": annoyed, "huff": huff, "sad": sad}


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
