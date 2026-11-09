"""Where a voice comes from, using IRO's two head microphones (architecture doc, phase 3 "hear where").

The two INMP441 mics sit left and right in the head. Sound from the right reaches the right mic first;
the time difference between the two (GCC-PHAT: the cross-correlation of the two signals with only
their phase kept, which makes the peak sharp in rooms) gives the angle:

    angle = asin(c * tau / spacing)       -90 (IRO's left) .. 0 (straight ahead) .. +90 (IRO's right)

Two microphones cannot tell front from back, and the angle is relative to the head (the mics turn
with it), which is exactly what turning the head toward the voice needs.

Resolution: at 48 kHz with mics 8 cm apart the delay spans only +-11 samples, so the correlation is
interpolated 16x. Near the sides (beyond about 60 deg) asin gets steep and angles are coarse.

  python -m iro hear-where          prints live angles: check the sign and mic spacing on the robot

numpy is needed (it is in ~/robot-venv already); the rest of iro does not need it.
"""
from __future__ import annotations

import math
import subprocess
import threading
import time
from collections import deque

import numpy as np

SPEED_OF_SOUND = 343.0  # m/s at about 20 C


def gcc_phat(sig: np.ndarray, ref: np.ndarray, fs: int, max_tau: float, interp: int = 16,
             band: tuple[float, float] | None = None) -> tuple[float, float]:
    """Delay of `sig` relative to `ref` in seconds (positive: sig arrives later), and how sharp the
    correlation peak is: peak / mean |cc| over all lags. Uncorrelated noise scored 2-6 and a synthetic
    voice 60+ at 0 dB SNR without echoes; a real room's echoes lower the voice's score."""
    n = int(sig.size + ref.size)
    spec = np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n))
    spec /= np.abs(spec) + 1e-12
    if band:
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        spec[(freqs < band[0]) | (freqs > band[1])] = 0.0
    cc = np.fft.irfft(spec, n * interp)
    floor = float(np.abs(cc).mean()) + 1e-12  # over every lag: the background the peak must beat
    max_shift = max(1, min(int(interp * fs * max_tau) + 1, n * interp // 2))
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    mag = np.abs(cc)
    shift = int(np.argmax(mag)) - max_shift
    sharpness = float(mag.max() / floor)
    return shift / float(interp * fs), sharpness


def angle_from_tau(tau: float, spacing_m: float) -> float:
    """Degrees, + toward the right mic's side: tau is how much later the LEFT mic hears the sound."""
    return math.degrees(math.asin(max(-1.0, min(1.0, tau * SPEED_OF_SOUND / spacing_m))))


class DirectionFinder:
    """Stereo windows in, voice directions out.

    A window counts when it is clearly louder than the background (an adaptive noise floor) and its
    correlation peak is sharp. A direction is reported when `consistent` such windows within
    `consistent_s` agree within `spread_deg`; then it stays quiet for `refractory_s`.
    """

    def __init__(self, cfg: dict):
        d = cfg["sound_direction"]
        self.fs = int(d["rate"])
        self.spacing = float(d["mic_spacing_m"])
        self.max_tau = self.spacing / SPEED_OF_SOUND * 1.1
        self.band = (float(d["band_hz"][0]), float(d["band_hz"][1]))
        self.min_snr = float(d["min_snr"])
        self.min_rms = float(d["min_rms"])
        self.min_sharpness = float(d["min_sharpness"])
        self.consistent = int(d["consistent_windows"])
        self.consistent_s = float(d["consistent_s"])
        self.spread_deg = float(d["spread_deg"])
        self.refractory_s = float(d["refractory_s"])
        self.swap = bool(d["swap_channels"])
        self.floor: float | None = None
        self.recent: deque = deque(maxlen=16)  # (t, angle)
        self.quiet_until = 0.0
        self.last_window: dict = {}

    def window(self, stereo: np.ndarray, now: float) -> float | None:
        """One window of interleaved int16 samples, shape (n, 2). Returns a direction or None."""
        x = stereo.astype(np.float64)
        left, right = (x[:, 1], x[:, 0]) if self.swap else (x[:, 0], x[:, 1])
        rms = float(np.sqrt(np.mean((left * left + right * right) / 2)))
        if self.floor is None:
            self.floor = rms
        voiced = rms > self.min_rms and rms > self.floor * self.min_snr
        if not voiced:  # the floor follows quiet quickly and noise slowly
            self.floor = rms if rms < self.floor else self.floor + (rms - self.floor) * 0.05
        self.last_window = {"rms": round(rms, 1), "floor": round(self.floor, 1), "voiced": voiced}
        if not voiced or now < self.quiet_until:
            return None
        tau, sharp = gcc_phat(left - left.mean(), right - right.mean(), self.fs, self.max_tau, band=self.band)
        angle = angle_from_tau(tau, self.spacing)
        self.last_window.update(angle=round(angle, 1), sharpness=round(sharp, 1))
        if sharp < self.min_sharpness:
            return None
        self.recent.append((now, angle))
        fresh = [a for t, a in self.recent if now - t <= self.consistent_s]
        if len(fresh) < self.consistent or max(fresh) - min(fresh) > self.spread_deg:
            return None
        self.recent.clear()
        self.quiet_until = now + self.refractory_s
        return float(np.median(fresh))


class Ears:
    """Reads both microphones through arecord (stereo, int16) and calls on_voice(angle_deg) for each
    voice direction found. Pauses while IRO plays its own sounds (is_muted)."""

    def __init__(self, cfg: dict, on_voice, is_muted=lambda: False, clock=time.monotonic):
        d = cfg["sound_direction"]
        self.device = str(d["device"])
        self.finder = DirectionFinder(cfg)
        self.samples = int(self.finder.fs * float(d["window_s"]))
        self.on_voice = on_voice
        self.is_muted = is_muted
        self.clock = clock
        self.error: str | None = None
        self.running = False
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def command(self) -> list[str]:
        return ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-c", "2", "-r", str(self.finder.fs), "-t", "raw"]

    def run(self) -> None:
        nbytes = self.samples * 2 * 2
        while not self._stop.is_set():
            try:
                self._proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            except OSError as e:
                self.error = f"cannot start arecord: {e}"
                print(f"[iro] hear-where off: {self.error}", flush=True)
                return
            self.running, self.error = True, None
            while not self._stop.is_set():
                data = self._proc.stdout.read(nbytes)
                if len(data) < nbytes:
                    break
                if self.is_muted():
                    continue
                stereo = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
                angle = self.finder.window(stereo, self.clock())
                if angle is not None:
                    try:
                        self.on_voice(angle)
                    except Exception as e:
                        print(f"[iro] hear-where consumer failed: {type(e).__name__}: {e}", flush=True)
            self.running = False
            err = (self._proc.stderr.read() or b"").decode(errors="ignore").strip() if self._proc.stderr else ""
            self._proc.kill()
            if not self._stop.is_set():
                self.error = err or "arecord stopped"
                print(f"[iro] hear-where: {self.error}; retrying in 10 s "
                      f"(is another program holding {self.device}?)", flush=True)
                self._stop.wait(10)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self.run, name="hear-where", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
