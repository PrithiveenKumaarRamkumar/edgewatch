"""One ONNX classifier for every catalog entry: `ClassifierSpec` says how a model is fed (colour, size,
layout, scale, mean/std, interpolation), what it returns (probabilities or logits), whether it takes one
face per run, and whether its crop is a five-point alignment. `emotion.backend: catalog` with
`emotion.model: <key>` selects one (classifier.make_classifier)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .catalog import CLASSIFIERS, ClassifierSpec
from .faces import Face, align_five_point, face_crop

_INTERPOLATION = {"area": "INTER_AREA", "linear": "INTER_LINEAR", "cubic": "INTER_CUBIC"}


def preprocess_spec(spec: ClassifierSpec, crops: list[np.ndarray]) -> np.ndarray:
    """BGR uint8 crops -> a float32 batch: colour, resize to size_px, x*scale, (x-mean)/std, then the
    spec's layout. Any crop size works (an 8x8 or a 2x300 sliver is resized like any other)."""
    import cv2

    flag = getattr(cv2, _INTERPOLATION[spec.interpolation])
    s = spec.size_px
    mean = np.asarray(spec.mean, np.float32)
    std = np.asarray(spec.std, np.float32)
    out = []
    for c in crops:
        if spec.colour == "rgb":
            img = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            if spec.colour == "grey3":
                img = np.repeat(img[..., None], 3, axis=2)
        img = cv2.resize(img, (s, s), interpolation=flag)
        if img.ndim == 2:
            img = img[..., None]
        out.append((img.astype(np.float32) * np.float32(spec.scale) - mean) / std)  # (s, s, C)
    if not out:
        c = 1 if spec.colour == "grey" else 3
        return np.zeros((0, c, s, s) if spec.layout == "nchw" else (0, s, s, c), np.float32)
    x = np.stack(out).astype(np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)) if spec.layout == "nchw" else x


class SpecClassifier:
    """predict(crops) -> (n, len(labels)) probabilities (rows sum to 1), from any catalog classifier."""

    def __init__(self, spec: ClassifierSpec, models_dir: str | Path, threads: int = 1):
        from .classifier import ort_session

        self.spec, self.labels, self.name = spec, spec.labels, spec.title + " (onnx)"
        path = Path(models_dir) / spec.file.name
        if not path.exists():  # downloads are verified by size and sha256 in catalog.fetch, not on every load
            raise FileNotFoundError(f"{path} missing: {spec.file.how or 'python -m edgewatch emotion install --catalog'}")
        t0 = time.perf_counter()
        self.session = ort_session(path, threads)
        self.load_s = time.perf_counter() - t0
        self.input = self.session.get_inputs()[0].name
        width = self.session.get_outputs()[0].shape[-1]
        if isinstance(width, int) and width != len(spec.labels):
            raise ValueError(f"{path.name}: the graph outputs {width} classes, but the {spec.key} spec lists "
                             f"{len(spec.labels)} labels")
        if spec.align == "five_point":  # the pipeline looks for a `crop` and, with one, skips face_crop
            self.crop = self._crop

    def _crop(self, img: np.ndarray, face: Face) -> np.ndarray:
        if face.landmarks is not None:
            try:
                return align_five_point(img, face.landmarks, self.spec.size_px)
            except ValueError:  # landmarks that coincide cannot be aligned: the plain crop, as without landmarks
                pass
        return face_crop(img, face, 0, True)

    def _run(self, x: np.ndarray) -> np.ndarray:
        if self.spec.batch1:  # a fixed-batch graph: one face per run
            rows = [self.session.run(None, {self.input: xi[None]})[0][0] for xi in x]
            return np.asarray(rows, np.float64).reshape(len(rows), -1)
        return np.asarray(self.session.run(None, {self.input: x})[0], np.float64)

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.labels)), np.float32)
        z = self._run(preprocess_spec(self.spec, crops))
        if self.spec.outputs == "logits":
            e = np.exp(z - z.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)
        z = np.maximum(z, 0.0)
        return z / np.maximum(z.sum(axis=1, keepdims=True), 1e-12)


def classifier_for(key: str, models_dir: str | Path, threads: int = 1):
    """The classifier for a catalog key: deepface and ferplus keep their own classes, everything else is a
    SpecClassifier."""
    from .classifier import EmotionModel, FerPlusModel

    if key not in CLASSIFIERS:
        raise ValueError(f"unknown emotion model {key!r}; the catalog has: {', '.join(CLASSIFIERS)}")
    spec = CLASSIFIERS[key]
    path = Path(models_dir) / spec.file.name
    if spec.builtin == "deepface":
        return EmotionModel(path, threads)
    if spec.builtin == "ferplus":
        return FerPlusModel(path, threads)
    return SpecClassifier(spec, models_dir, threads)
