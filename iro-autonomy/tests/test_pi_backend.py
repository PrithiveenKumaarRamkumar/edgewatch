"""The pi backend against a fake ~/pi laid out as the architecture document describes it (folder map
in section 9, calls in section 4). The real ~/pi may differ; `python -m iro doctor` on the robot is
the check for that. This test pins down how the backend builds the Director and finds its drivers."""
import os
import sys

import pytest
from conftest import make_cfg, wait_for

from iro.backend import BackendError

def test_builds_the_director_and_reuses_its_drivers(fake_pi):
    from iro.backend.pi import PiBackend

    be = PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))
    esp_link, sound_player = sys.modules["esp_link"], sys.modules["speaker.sound_player"]
    assert be.eyes is be.director.parts.eyes and be.head is be.director.parts.head
    assert be.sound is be.director.sound and sound_player.SoundPlayer.instances == 1
    assert os.getcwd() == str(fake_pi.resolve())

    be.play_scene("comfort", 3, False)
    be.show_expression("HAPPY", 2, 3000)
    be.look("left")
    be.turn_head(-55, 156)
    be.lift_to(90)
    be.drive(45, 45, 600)
    be.stop_wheels()
    be.head_trim(1)
    be.set_head_power(120)
    be.nudge_rest(-5)
    be.stop_all()
    assert esp_link.CALLS == [
        ("director", "play comfort 3 False"), ("EYES", "EMO:HAPPY:2:3000"), ("EYES", "LOOK:LEFT"),
        ("BODY", "HEAD:-55,156"), ("BODY", "LIFT:POS:90"), ("BODY", "DRIVE:45,45,600"), ("BODY", "DRIVE:STOP"),
        ("BODY", "HEAD:55,120"), ("director", "power +20"), ("director", "rest -5"), ("director", "stop")]
    assert be.status()["boards"] == {"BODY": True, "EYES": True}
    assert not be.sound_busy()


def test_head_power_sends_the_change_the_real_director_expects(fake_pi):
    """On IRO, ~/pi's Director.set_head_power(delta) adds delta to head_power and clamps it to 30-180 %
    (`iro doctor`, 2026-11-30). iro asks for an absolute power, so the backend sends the difference."""
    from iro.backend.pi import PiBackend

    class RealDirector:  # what ~/pi's scenes.Director does
        def __init__(self):
            self.head_power, self.deltas = 100, []

        def set_head_power(self, delta):
            self.deltas.append(delta)
            self.head_power = max(30, min(180, self.head_power + delta))
            return self.head_power

    be = PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))
    be.director = RealDirector()
    be.set_head_power(110)
    be.set_head_power(90)
    be.set_head_power(30)
    assert be.director.deltas == [10, -20, -60]
    assert be.director.head_power == 30


def test_head_power_is_refused_without_a_head_power_to_change(fake_pi):
    """Sending the percent as a change would take the head to 180 %, so a Director without head_power is refused."""
    from iro.backend.pi import PiBackend

    be = PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))
    del be.director.head_power
    with pytest.raises(BackendError, match="no head_power"):
        be.set_head_power(110)
    assert ("director", "power +110") not in sys.modules["esp_link"].CALLS


def test_head_power_returns_what_the_director_now_has(fake_pi):
    from iro.backend.pi import PiBackend

    be = PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))
    assert be.set_head_power(200) == 180 and be.set_head_power(30) == 30


def test_ears_and_the_feeling_bank(fake_pi):
    from iro.backend.pi import PiBackend

    be = PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))
    heard = []
    assert be.start_listener(heard.append)
    wait_for(lambda: heard == ["hello robot"])
    assert be.analyze_text("I had a bad day") == {"feeling": "sad", "scene": "comfort", "level": 2, "cue": "bad day"}
    assert be.analyze_text("the sky") is None


def test_an_unknown_constructor_argument_says_where_to_adapt(fake_pi):
    (fake_pi / "scenes.py").write_text("class Director:\n    def __init__(self, robot_config): pass\n", encoding="utf-8")
    from iro.backend.pi import PiBackend

    with pytest.raises(BackendError, match="robot_config.*backend/pi.py"):
        PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}))


def test_a_missing_pi_folder_is_a_clear_error(tmp_path):
    from iro.backend.pi import PiBackend

    with pytest.raises(BackendError, match="scenes.py not found: set backend.pi_dir to the folder with the robot "
                                           "code, ~/pi_prithiveen on IRO$"):
        PiBackend(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(tmp_path / "nowhere")}))


def test_doctor_reports_the_pi_signatures(fake_pi, capsys):
    from iro import doctor

    report = doctor.Report()
    doctor.check_pi(make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi)}), report)
    out = capsys.readouterr().out
    assert report.fails == 0, out
    assert f"ok    the robot code in backend.pi_dir: {fake_pi}" in out and "~/pi code" not in out
    assert "Director(parts, sound)" in out and "play(self, name, level=2, hold=False)" in out
    assert "not on the class (fine if set in __init__): busy" in out


@pytest.mark.parametrize("kind,advice", [
    ("pi", "copy Laya's files from the laptop (iro-autonomy/scripts/iro_send.py --models, "
           "handoff/iro-bringup-runbook.md step 5)"),
    ("sim", "python -m edgewatch --config configs/local.yaml laya install"),
])
def test_doctor_without_laya_says_how_to_get_it(tmp_path, capsys, kind, advice):
    # on the robot (pi backend) Laya is copied from the laptop: converting it there means minutes of full load
    from iro import doctor

    report = doctor.Report()
    doctor.check_decider(make_cfg(**{"backend.kind": kind, "decider.enabled": True, "decider.python": sys.executable,
                                     "decider.model_dir": str(tmp_path / "no-laya")}), report)
    out = capsys.readouterr().out
    assert report.fails == 1 and f"no Laya model at {tmp_path / 'no-laya'}: {advice}\n" in out
    assert kind == "sim" or "laya install" not in out
