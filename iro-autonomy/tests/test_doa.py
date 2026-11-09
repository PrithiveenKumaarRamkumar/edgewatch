"""Hear where: GCC-PHAT angles, the voice gate, the turn-toward-voice reflex, and the arecord reader."""
import math
import sys

import pytest
from conftest import Clock, make_cfg, wait_for

np = pytest.importorskip("numpy")

from iro.backend.sim import SimBackend  # noqa: E402
from iro.body import Body  # noqa: E402
from iro.doa import SPEED_OF_SOUND, DirectionFinder, Ears, angle_from_tau, gcc_phat  # noqa: E402
from iro.reflex import Reflex  # noqa: E402

FS, SPACING = 48000, 0.08
N = int(FS * 0.128)


def voice_from(angle_deg: float, n: int = N, snr_db: float = 10.0, level: float = 2000.0, seed: int = 0):
    """Stereo int16 (n, 2): speech-band noise arriving from angle_deg (+ = IRO's right), plus mic noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n + 400)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / FS)
    spec[(f < 300) | (f > 3400)] = 0
    tau = SPACING * math.sin(math.radians(angle_deg)) / SPEED_OF_SOUND  # the left mic hears it tau later
    right = np.fft.irfft(spec, x.size)[200:200 + n]
    left = np.fft.irfft(spec * np.exp(-2j * np.pi * f * tau), x.size)[200:200 + n]
    scale = level / np.std(right)
    noise = scale * np.std(right) * 10 ** (-snr_db / 20)
    stereo = np.stack([left * scale + noise * rng.standard_normal(n), right * scale + noise * rng.standard_normal(n)], 1)
    return np.clip(stereo, -32768, 32767).astype("<i2")


def quiet(n: int = N, level: float = 20.0, seed: int = 1):
    rng = np.random.default_rng(seed)
    return (level * rng.standard_normal((n, 2))).astype("<i2")


@pytest.mark.parametrize("angle", [-70, -40, -15, 0, 25, 60])
def test_gcc_phat_finds_the_angle_and_its_sign(angle):
    s = voice_from(angle, snr_db=6).astype(float)
    tau, sharp = gcc_phat(s[:, 0], s[:, 1], FS, SPACING / SPEED_OF_SOUND * 1.1, band=(300, 3400))
    assert abs(angle_from_tau(tau, SPACING) - angle) < 3 and sharp > 12


def test_uncorrelated_noise_is_not_sharp():
    s = quiet(level=2000).astype(float)
    _, sharp = gcc_phat(s[:, 0], s[:, 1], FS, SPACING / SPEED_OF_SOUND * 1.1, band=(300, 3400))
    assert sharp < 12


def finder(**over):
    return DirectionFinder(make_cfg(**{"sound_direction.mic_spacing_m": SPACING, **over}))


def test_a_direction_needs_consistent_voiced_windows_then_rests():
    clock = Clock()
    f = finder()
    for _ in range(5):
        assert f.window(quiet(), clock.advance(0.13)) is None  # learns the quiet floor
    assert f.window(voice_from(45, seed=1), clock.advance(0.13)) is None
    assert f.window(voice_from(45, seed=2), clock.advance(0.13)) is None
    angle = f.window(voice_from(45, seed=3), clock.advance(0.13))
    assert angle is not None and abs(angle - 45) < 3
    assert f.window(voice_from(45, seed=4), clock.advance(0.13)) is None  # refractory
    assert f.last_window["voiced"]


def test_disagreeing_windows_and_quiet_rooms_report_nothing():
    clock = Clock()
    f = finder()
    for _ in range(5):
        f.window(quiet(), clock.advance(0.13))
    for i, angle in enumerate((-60, 10, 70, -30)):
        assert f.window(voice_from(angle, seed=i), clock.advance(0.13)) is None
    f2 = finder()
    for _ in range(10):
        assert f2.window(quiet(), clock.advance(0.13)) is None


def test_swapped_channels_flip_the_side():
    clock = Clock()
    f = finder(**{"sound_direction.swap_channels": True})
    for _ in range(5):
        f.window(quiet(), clock.advance(0.13))
    out = [f.window(voice_from(40, seed=s), clock.advance(0.13)) for s in range(3)]
    assert out[-1] is not None and abs(out[-1] + 40) < 3


def make_reflex(clock):
    cfg = make_cfg(**{"sound_direction.head_deg_per_s": 60})
    backend = SimBackend(echo=False)
    body = Body(backend, cfg, clock)
    return Reflex(body, cfg, None, clock), body, backend


def test_a_voice_from_the_side_turns_eyes_and_head_toward_it():
    clock = Clock()
    reflex, body, backend = make_reflex(clock)
    assert reflex.on_voice(-45, face_in_view=False) == "turned left 45 deg"
    assert backend.calls == [("look", "left"), ("head", -55, 750)]  # 45 deg at 60 deg/s
    assert body.head_offset_ms == -750
    clock.advance(1)
    assert reflex.on_voice(50, False) is None  # cooldown
    clock.advance(4)
    assert reflex.on_voice(90, False) == "turned right 90 deg"
    assert backend.calls[-1] == ("head", 55, 1500)


def test_no_voice_turn_with_a_face_in_view_near_centre_or_asleep():
    clock = Clock()
    reflex, body, backend = make_reflex(clock)
    assert reflex.on_voice(60, face_in_view=True) is None
    assert reflex.on_voice(10, face_in_view=False) is None
    body.request("agent", "sleep")
    clock.advance(20)
    assert reflex.on_voice(60, face_in_view=False) is None
    assert "head" not in backend.names()


def test_a_voice_turn_gives_the_camera_time_before_turning_back():
    clock = Clock()
    reflex, body, _ = make_reflex(clock)
    reflex.on_voice(-45, False)

    class Nobody:
        def primary(self):
            return None

    clock.advance(3)
    reflex.on_perception(Nobody(), [])
    assert body.head_offset_ms == -750  # still looking where the voice was
    clock.advance(4)
    reflex.on_perception(Nobody(), [])
    assert body.head_offset_ms == 0


def test_ears_read_arecords_stream(tmp_path):
    """Ears with a stand-in for arecord that streams quiet, then a voice from the right."""
    raw = tmp_path / "mics.raw"
    raw.write_bytes(b"".join(quiet(seed=s).tobytes() for s in range(5))
                    + b"".join(voice_from(50, seed=s).tobytes() for s in range(4)))
    heard = []

    class FakeArecord(Ears):
        def command(self):
            return [sys.executable, "-c", f"import sys; sys.stdout.buffer.write(open({str(raw)!r}, 'rb').read())"]

    ears = FakeArecord(make_cfg(**{"sound_direction.mic_spacing_m": SPACING}), heard.append)
    ears.start()
    try:
        wait_for(lambda: heard)
        assert abs(heard[0] - 50) < 3
    finally:
        ears.close()
