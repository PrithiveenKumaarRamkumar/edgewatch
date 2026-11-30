from pathlib import Path

import pytest

from edgewatch.config import Settings

ROOT = Path(__file__).resolve().parents[1]
IRO = {"camera.width": 640, "camera.height": 480, "camera.fps": 15, "camera.enforce_fps": True, "camera.fourcc": "MJPG",
       "emotion.detector": "yunet", "emotion.score_threshold": 0.7, "emotion.detect_max_side": 320,
       "emotion.opencv_threads": 1, "emotion.min_face_px": 34, "emotion.classify_fps": 8,
       "emotion.person_check.enabled": True, "emotion.person_check.model": "models/yolo/yolov8n_320.onnx",
       "emotion.person_check.every_s": 0.5, "emotion.person_check.threads": 1,
       "emotion.person_check.score_threshold": 0.45, "incident.voice.enabled": False,
       "stream.fps": 10, "stream.max_side": 800, "api.host": "127.0.0.1", "api.port": 8765}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def profile(name):
    return flat(Settings.load(f"configs/{name}.yaml", root=ROOT).pipeline)


@pytest.mark.parametrize("name", ["iro_fer", "iro_deepface"])
def test_each_iro_profile_carries_every_agreed_setting(name):
    p = profile(name)
    assert {k: p.get(k) for k in IRO} == IRO


def test_the_two_iro_profiles_differ_only_in_the_emotion_model():
    fer, deep = profile("iro_fer"), profile("iro_deepface")
    assert {k for k in fer.keys() | deep.keys() if fer.get(k) != deep.get(k)} == {"emotion.backend", "emotion.ferplus_model"}
    assert (fer["emotion.backend"], deep["emotion.backend"]) == ("ferplus", "onnx")


def test_the_laptop_profiles_are_unchanged():
    fer, deep = profile("emotion_fer"), profile("emotion")
    assert (fer["emotion.detector"], fer["emotion.score_threshold"]) == ("mediapipe", 0.5)
    assert (deep["emotion.detector"], deep["emotion.score_threshold"], deep["emotion.min_face_px"],
            deep["emotion.opencv_threads"], deep["camera.width"], deep["camera.fps"]) == ("yunet", 0.9, 40, "auto", 1280, 30)
    assert not any(k.startswith(("emotion.person_check", "camera.enforce_fps", "camera.fourcc")) for k in (*fer, *deep))
