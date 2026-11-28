"""`emotion verify`: load the profile's face detector and emotion model once and run each on a blank input,
so an installer finds a corrupt or unloadable model before any service is written."""
from __future__ import annotations

import numpy as np

from .classifier import make_classifier
from .faces import make_detector


def _name(obj) -> str:
    return str(getattr(obj, "name", type(obj).__name__))


def verify_models(settings) -> tuple[bool, list[str]]:
    ecfg = settings.pipeline.get("emotion", {}) or {}
    models_dir = settings.path(ecfg.get("models_dir", "models/emotion"))
    lines: list[str] = []
    ok = True
    try:
        detector = make_detector(ecfg, models_dir)
        detector.detect(np.zeros((480, 640, 3), np.uint8))
        lines.append(f"ok    face detector {_name(detector)}")
    except Exception as e:
        ok = False
        lines.append(f"FAIL  face detector: {type(e).__name__}: {e}")
    try:
        model = make_classifier(ecfg, models_dir, root=settings.root)
        model.predict([np.zeros((48, 48, 3), np.uint8)])
        lines.append(f"ok    emotion model {_name(model)}")
    except Exception as e:
        ok = False
        lines.append(f"FAIL  emotion model: {type(e).__name__}: {e}")
    return ok, lines
