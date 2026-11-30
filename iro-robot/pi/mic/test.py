#!/usr/bin/env python3
"""Live L/R level meter for two INMP441 I2S mics on a Raspberry Pi 5.

Left mic  = L/R pin to GND  -> left channel
Right mic = L/R pin to 3.3V -> right channel

Usage:
    python3 mic_test.py                 # auto-find the I2S sound card
    python3 mic_test.py --device plughw:CARD=sndrpigooglevoi
    python3 mic_test.py --save test.wav # also record to a wav file
Ctrl-C to quit. No extra packages needed (uses arecord from alsa-utils).
"""
import argparse
import array
import math
import re
import subprocess
import sys
import wave

RATE = 48000
CHUNK_S = 0.1                      # meter update period
FULL_SCALE = 2 ** 31               # INMP441: 24-bit audio in 32-bit slots
BAR_WIDTH = 40
FLOOR_DB = -90.0                   # bar empty below this


def find_device():
    """Pick the I2S card from `arecord -l`, preferring the Voice HAT overlay."""
    out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
    cards = re.findall(r"^card (\d+): (\S+) \[(.*?)\]", out, re.M)
    if not cards:
        sys.exit("No capture devices found. Check config.txt overlay and reboot.\n" + out)
    for num, name, desc in cards:
        if re.search(r"voice|i2s|mems|inmp|snd_rpi", name + desc, re.I):
            return f"plughw:CARD={name}", f"{name} [{desc}]"
    num, name, desc = cards[0]
    return f"plughw:CARD={name}", f"{name} [{desc}] (no I2S card matched - using first card)"


def db(rms):
    return 20 * math.log10(rms / FULL_SCALE) if rms > 0 else -math.inf


def bar(level_db):
    frac = 0.0 if level_db == -math.inf else (level_db - FLOOR_DB) / -FLOOR_DB
    n = max(0, min(BAR_WIDTH, int(frac * BAR_WIDTH)))
    return "#" * n + "." * (BAR_WIDTH - n)


def channel_stats(samples):
    """RMS (DC removed) and peak for one channel."""
    n = len(samples)
    mean = sum(samples) / n
    sq = sum((s - mean) ** 2 for s in samples)
    peak = max(abs(s - mean) for s in samples)
    return math.sqrt(sq / n), peak


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="ALSA device, e.g. plughw:CARD=sndrpigooglevoi")
    ap.add_argument("--save", metavar="WAV", help="also record to this wav file")
    args = ap.parse_args()

    if args.device:
        device, label = args.device, args.device
    else:
        device, label = find_device()

    frames = int(RATE * CHUNK_S)
    chunk_bytes = frames * 2 * 4   # stereo, 4 bytes per sample
    cmd = ["arecord", "-D", device, "-c", "2", "-r", str(RATE), "-f", "S32_LE", "-t", "raw", "-q"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    wav = None
    if args.save:
        wav = wave.open(args.save, "wb")
        wav.setnchannels(2)
        wav.setsampwidth(4)
        wav.setframerate(RATE)

    print(f"Device: {label}")
    print("Tap or talk into the LEFT mic, then the RIGHT mic. Ctrl-C to quit.\n")
    print("\n\n\n")                  # space for the live block

    peak_hold = [FLOOR_DB, FLOOR_DB]
    try:
        while True:
            data = proc.stdout.read(chunk_bytes)
            if len(data) < chunk_bytes:
                err = proc.stderr.read().decode(errors="replace").strip()
                sys.exit(f"\narecord stopped: {err or 'no data'}")
            if wav:
                wav.writeframes(data)

            samples = array.array("i", data)
            left, right = samples[0::2], samples[1::2]
            (l_rms, l_pk), (r_rms, r_pk) = channel_stats(left), channel_stats(right)
            l_db, r_db = db(l_rms), db(r_rms)
            for i, d in enumerate((l_db, r_db)):
                peak_hold[i] = max(d, peak_hold[i] - 1.5)   # slow decay

            # Diagnostics
            notes = []
            if l_pk == 0:
                notes.append("LEFT is all zeros: check left mic SD/VDD/GND, L/R pin -> GND")
            if r_pk == 0:
                notes.append("RIGHT is all zeros: check right mic SD/VDD/GND, L/R pin -> 3.3V")
            if l_pk and left == right:
                notes.append("L and R are IDENTICAL: both mics likely on the same L/R setting")
            louder = ""
            if l_pk and r_pk and not notes:
                diff = l_db - r_db
                if diff > 6:
                    louder = "<<< LEFT louder"
                elif diff < -6:
                    louder = "RIGHT louder >>>"
                else:
                    louder = "balanced"
            status = " | ".join(notes) if notes else louder

            sys.stdout.write("\x1b[4A")   # move cursor up to redraw
            sys.stdout.write(f"\x1b[2K L [{bar(l_db)}] {l_db:6.1f} dBFS  peak {peak_hold[0]:6.1f}\n")
            sys.stdout.write(f"\x1b[2K R [{bar(r_db)}] {r_db:6.1f} dBFS  peak {peak_hold[1]:6.1f}\n")
            sys.stdout.write(f"\x1b[2K   {status}\n")
            sys.stdout.write("\x1b[2K   (quiet room ~ -70..-60 dBFS, talking close ~ -40..-25, tap/clap > -20)\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        proc.terminate()
        if wav:
            wav.close()
            print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
