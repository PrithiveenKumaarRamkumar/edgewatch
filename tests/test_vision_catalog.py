"""The model catalog: every candidate described once, downloads verified, nothing fetched in tests."""
from __future__ import annotations

import dataclasses
import hashlib

import pytest

from edgewatch.emotion import faces
from edgewatch.emotion.catalog import (CLASSIFIERS, DETECTORS, PERSON, PROFILE_WORDS, ModelFile, fetch, needed,
                                       verify)


def test_every_classifier_spec_is_consistent():
    for s in CLASSIFIERS.values():
        assert set(s.labels) <= PROFILE_WORDS and len(set(s.labels)) == len(s.labels) in (7, 8)
        assert s.colour in ("grey", "grey3", "rgb") and s.layout in ("nchw", "nhwc")
        assert len(s.mean) == len(s.std) == (1 if s.colour == "grey" else 3)
        assert s.outputs in ("probs", "logits") and s.precision in ("fp32", "int8") and s.align in ("crop", "five_point")
        assert s.builtin in (None, "deepface", "ferplus")
        assert s.interpolation in ("area", "linear", "cubic") and s.runtime in ("ort", "opencv")


def test_catalog_covers_the_design_candidates():
    assert {"deepface", "ferplus", "mini_xception", "mini_xception_int8", "ferplus_vgg13", "ferplus_vgg13_int8",
            "mobilenetv3_small", "mobilenetv3_small_int8", "efficientnet_lite0", "efficientnet_lite0_int8",
            "mobilefacenet", "mobilefacenet_int8", "hsemotion_b0"} <= set(CLASSIFIERS)
    assert set(DETECTORS) == {"yunet", "yunet_int8", "mediapipe", "ultraface", "retinaface", "yoloface"}
    assert set(PERSON) == {"yolov8n_hailo_640", "yolov8n_640", "yolov8n_320"}


def test_existing_entries_reuse_faces_model_files():
    assert CLASSIFIERS["deepface"].file.urls == tuple(faces.MODEL_FILES["emotion"][1])
    assert DETECTORS["yunet"].file.name == faces.MODEL_FILES["yunet"][0]
    assert DETECTORS["mediapipe"].file.urls == tuple(faces.MODEL_FILES["blazeface"][1])


def test_how_hints_are_commands_a_reader_can_run():
    hows = [s.file.how for s in CLASSIFIERS.values()] + [d.file.how for d in DETECTORS.values()]
    hows = [h for h in hows + [f.how for f in PERSON.values()] if h]
    assert not [h for h in hows if h.split()[0] in ("tpy", "py")]                    # the plan's shorthand, undefined here
    assert all(h.startswith(".venv-torch's python scripts/") for h in hows if "scripts/" in h)
    assert all(h.startswith("python -m edgewatch") for h in hows if "edgewatch" in h)


def test_verify_accepts_the_right_file_and_deletes_a_wrong_one(tmp_path):
    p = tmp_path / "m.onnx"; p.write_bytes(b"abc")
    good = ModelFile("m.onnx", (), 3, hashlib.sha256(b"abc").hexdigest())
    assert verify(p, good) == good.sha256
    for bad in (dataclasses.replace(good, size=4), dataclasses.replace(good, sha256="0" * 64)):
        p.write_bytes(b"abc")
        with pytest.raises(ValueError):
            verify(p, bad)
        assert not p.exists()


def test_fetch_skips_a_verified_file_and_names_the_way_to_build_a_missing_one(tmp_path, monkeypatch):
    monkeypatch.setattr("edgewatch.models.download", lambda *a, **k: pytest.fail("downloaded"))
    (tmp_path / "m.onnx").write_bytes(b"abc")
    assert fetch(ModelFile("m.onnx", ("https://x",), 3, None), tmp_path) == tmp_path / "m.onnx"
    with pytest.raises(FileNotFoundError, match="scripts/port"):
        fetch(ModelFile("built.onnx", (), None, None, how="tpy scripts/port_mini_xception.py"), tmp_path)


def test_fetch_tries_the_next_url_and_verifies(tmp_path, monkeypatch):
    calls = []

    def fake(url, dest, expected_size=None, quiet=False):
        calls.append(url)
        if url == "https://bad":
            raise OSError("down")
        dest.write_bytes(b"abc")
        return dest

    monkeypatch.setattr("edgewatch.models.download", fake)
    f = ModelFile("m.onnx", ("https://bad", "https://good"), 3, hashlib.sha256(b"abc").hexdigest())
    assert fetch(f, tmp_path) == tmp_path / "m.onnx" and calls == ["https://bad", "https://good"]


SHA_ABC = hashlib.sha256(b"abc").hexdigest()


def test_fetch_downloads_a_present_file_again_when_it_fails_verification(tmp_path, monkeypatch):
    calls = []

    def fake(url, dest, expected_size=None, quiet=False):
        calls.append(url)
        dest.write_bytes(b"abc")
        return dest

    monkeypatch.setattr("edgewatch.models.download", fake)
    (tmp_path / "m.onnx").write_bytes(b"abX")                       # present, but changed since it was pinned
    assert fetch(ModelFile("m.onnx", ("https://good",), 3, SHA_ABC), tmp_path) == tmp_path / "m.onnx"
    assert calls == ["https://good"] and (tmp_path / "m.onnx").read_bytes() == b"abc"
    (tmp_path / "built.onnx").write_bytes(b"abX")                   # a built file cannot be fetched again: refused
    with pytest.raises(ValueError, match="sha256"):
        fetch(ModelFile("built.onnx", (), 3, SHA_ABC, how="build it"), tmp_path)
    assert not (tmp_path / "built.onnx").exists()


def test_fetch_refuses_and_deletes_a_download_that_fails_verification(tmp_path, monkeypatch):
    def changed_upstream(url, dest, expected_size=None, quiet=False):
        dest.write_bytes(b"abX")                                    # the pinned size, other bytes
        return dest

    monkeypatch.setattr("edgewatch.models.download", changed_upstream)
    with pytest.raises(ValueError, match="sha256"):
        fetch(ModelFile("m.onnx", ("https://changed",), 3, SHA_ABC), tmp_path)
    assert not (tmp_path / "m.onnx").exists()


def test_fetch_names_the_failure_when_every_url_fails(tmp_path, monkeypatch):
    def down(url, dest, expected_size=None, quiet=False):
        raise OSError(f"{url} is down")

    monkeypatch.setattr("edgewatch.models.download", down)
    with pytest.raises(RuntimeError, match="download failed"):
        fetch(ModelFile("m.onnx", ("https://a", "https://b"), 3, None), tmp_path)
    assert not (tmp_path / "m.onnx").exists()


def test_emotion_install_names_each_file_once(tmp_path, monkeypatch, capsys):
    from edgewatch import cli
    from edgewatch.emotion import catalog

    def install(models_dir, keys=None):
        out = []
        for key in keys:
            p = tmp_path / faces.MODEL_FILES[key][0]
            p.write_bytes(b"x" * 1000)
            out.append(p)
        return out

    fetched = []
    monkeypatch.setattr(faces, "install", install)
    monkeypatch.setattr(catalog, "fetch", lambda f, d: fetched.append(f.name) or (tmp_path / f.name))
    assert cli.main(["--set", f"emotion.models_dir={tmp_path.as_posix()}", "emotion", "install"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert sorted(line.split(":")[0].strip() for line in lines) == sorted(
        [faces.MODEL_FILES["emotion"][0], faces.MODEL_FILES["yunet"][0]])     # once each, from faces.install
    assert fetched == []


def test_emotion_install_catalog_reports_a_bad_file_and_goes_on(tmp_path, monkeypatch, capsys):
    from edgewatch import cli
    from edgewatch.emotion import catalog

    def fetch(f, directory):
        if f.name == catalog.CLASSIFIERS["deepface"].file.name:
            raise ValueError(f"{f.name}: sha256 does not match the pinned one; deleted")
        p = tmp_path / f.name
        p.write_bytes(b"x" * 1000)
        return p

    monkeypatch.setattr(catalog, "fetch", fetch)
    assert cli.main(["--set", f"emotion.models_dir={tmp_path.as_posix()}", "emotion", "install", "--catalog"]) == 1
    out = capsys.readouterr().out
    assert f"{catalog.CLASSIFIERS['deepface'].file.name}: failed: ValueError" in out
    later = catalog.DETECTORS["yoloface"].file.name                            # fetched after the failure
    assert any(line.strip().startswith(later) and "MB" in line for line in out.splitlines())


def test_needed_follows_the_detector_and_model():
    names = lambda e: [f.name for f in needed(e)]  # noqa: E731
    assert names({}) == ["face_detection_yunet_2023mar.onnx", "facial_expression_model_weights.onnx"]
    assert names({"yunet_model": "face_detection_yunet_2023mar_int8.onnx", "backend": "ferplus"}) == [
        "face_detection_yunet_2023mar_int8.onnx", "ferplus_pd.onnx"]
    assert names({"detector": "mediapipe", "backend": "catalog", "model": "hsemotion_b0"}) == [
        "blaze_face_short_range.tflite", "enet_b0_8_best_vgaf.onnx"]
    assert names({"detector": "haar", "backend": "onnx"}) == ["facial_expression_model_weights.onnx"]   # haar: no file
    assert names({"backend": "deepface"}) == ["face_detection_yunet_2023mar.onnx"]   # the package brings its own model
