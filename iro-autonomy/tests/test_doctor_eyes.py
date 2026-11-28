from conftest import make_cfg

from iro import doctor

SETTINGS = {"score_threshold": 0.7, "min_face_px": 34, "opencv_threads": 1, "camera_fps": 15, "enforce_fps": True}


def check(edgewatch, capsys, **state):
    edgewatch.state.update(state)
    r = doctor.Report()
    doctor.check_perception(make_cfg(**{"perception.url": edgewatch.url}), r)
    return r, capsys.readouterr().out


def test_doctor_shows_the_vision_settings_and_the_person_check(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS, capped=12,
                   person={"every_s": 0.5, "count": 1, "ms_p50": 97.0, "age_s": 0.3, "error": None})
    assert "vision: yunet at 0.7, faces from 34 px, 1 OpenCV thread, camera 15 fps (capped), 12 frames capped" in out
    assert "person check every 0.5 s: 1 person, 97 ms per call, last 0.3 s ago" in out
    assert (r.fails, r.warns) == (0, 0)


def test_doctor_warns_on_a_person_check_error_and_says_when_it_is_off(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS,
                   person={"every_s": 0.5, "count": None, "error": "model failed to load: InvalidProtobuf"})
    assert "person check: model failed to load" in out and r.warns == 1
    r, out = check(edgewatch, capsys, person=None)
    assert "person check off" in out


def test_doctor_says_when_the_person_check_has_no_result_yet(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS,
                   person={"every_s": 0.5, "t": None, "age_s": None, "count": None, "ms_p50": None, "calls": 0, "error": None})
    assert "person check every 0.5 s: waiting for its first result" in out and (r.fails, r.warns) == (0, 0)


def test_doctor_warns_when_the_person_check_has_gone_stale(edgewatch, capsys):
    r, out = check(edgewatch, capsys, settings=SETTINGS,
                   person={"every_s": 0.5, "t": 10.0, "count": 1, "ms_p50": 97.0, "age_s": 300, "calls": 21, "error": None})
    assert "person check: last result 300 s ago (expected every 0.5 s)" in out and r.warns == 1


def test_an_old_edgewatch_gets_no_new_lines(edgewatch, capsys):
    r, out = check(edgewatch, capsys)                   # the fixture's state: no "settings" and no "person"
    assert "vision:" not in out and "person check" not in out
