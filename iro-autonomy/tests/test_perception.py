"""The edgewatch client: picture size, new events only, positions, a frozen camera, a missing server."""
from conftest import Clock, edge_face, jpeg_header, make_cfg

from iro.perception import Perception, jpeg_size


def test_jpeg_size_reads_the_start_of_frame_header():
    assert jpeg_size(jpeg_header(640, 480)) == (640, 480)
    assert jpeg_size(jpeg_header(1280, 800)) == (1280, 800)
    assert jpeg_size(b"not a jpeg") is None


def make(url, clock=None, **over):
    return Perception(make_cfg(**{"perception.url": url, **over}), clock=clock or Clock())


def test_connecting_reads_the_picture_size_and_treats_old_events_as_history(edgewatch):
    edgewatch.jpeg = jpeg_header(800, 600)
    edgewatch.update(events=[edgewatch.event("face_entered", 1)])
    per = make(edgewatch.url)
    assert per.poll_once() == []
    assert per.frame_size == (800, 600) and per.frame_size_measured
    ev = edgewatch.event("emotion_change", 1, to="happy", confidence=0.9)
    edgewatch.update(events=[ev])
    assert per.poll_once() == [ev]
    assert per.poll_once() == []


def test_a_restarted_edgewatch_does_not_replay_its_window(edgewatch):
    per = make(edgewatch.url)
    per.poll_once()
    with edgewatch.lock:
        edgewatch.state["frames"] = 0  # a new run
    edgewatch.update(events=[edgewatch.event("face_entered", 1)])
    assert per.poll_once() == []


def test_faces_get_positions_in_the_picture(edgewatch):
    edgewatch.update(faces=[edge_face(7, cx=480, cy=240, w=160, emotion="sad", conf=0.7),
                            edge_face(8, cx=100, w=60, visible=False)])
    per = make(edgewatch.url)
    per.poll_once()
    (f,) = per.faces()
    assert f["id"] == 7 and f["x"] == 0.5 and f["y"] == 0.0 and f["size"] == 0.25
    assert f["side"] == "right" and f["distance"] == "near" and f["emotion"] == "sad"
    assert per.primary() == f


def test_a_frozen_camera_reports_no_faces(edgewatch):
    clock = Clock()
    edgewatch.update(faces=[edge_face(1, cx=320)])
    per = make(edgewatch.url, clock)
    per.poll_once()
    assert per.faces()
    clock.advance(3)  # no poll: as far as IRO knows the frame clock stopped
    assert per.faces() == []


def test_an_unreachable_edgewatch_is_reported_not_raised():
    per = make("http://127.0.0.1:9")
    assert per.poll_once() is None
    assert not per.ok and per.error and per.faces() == []
    assert per.summary()["ok"] is False
