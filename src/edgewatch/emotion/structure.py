"""Facial structure and movement, shown next to the camera stream (emotion.structure.enabled).

A worker thread takes the latest camera frame at structure.fps, finds facial landmarks with one of
three backends, and draws them on their own image (/structure.jpg on the dashboard):
  mediapipe  MediaPipe Face Landmarker: a 478-point face mesh, head pose (yaw, pitch, roll) and 52
             blendshapes (blinks, jaw open, smile ...). Needs the `mediapipe` package.
  mtcnn      MTCNN on ONNX Runtime (emotion/mtcnn.py): the face box and 5 points (eyes, nose tip,
             mouth corners).
  haar       OpenCV cascades: face, eye and smile boxes. OpenCV 5 keeps CascadeClassifier in the
             contrib build only (opencv-contrib-python-headless).
For every backend it shows movement: each point's velocity since the last pass, drawn as a short
line coloured by speed, and the path of the face centre over the last few seconds. It runs beside
the emotion loop and never blocks it (at most one pass is in flight), but it shares the CPU: on a 4-core
laptop expect the emotion loop to lose some frames while it runs.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FILES = {
    "mediapipe": {"face_landmarker.task": ["https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                                           "face_landmarker/float16/latest/face_landmarker.task"]},
    "haar": {f: [f"https://github.com/opencv/opencv/raw/4.9.0/data/haarcascades/{f}"]
             for f in ("haarcascade_frontalface_default.xml", "haarcascade_eye.xml", "haarcascade_smile.xml")},
}


def files_for(backend: str) -> dict[str, list[str]]:
    if backend == "mtcnn":
        from .mtcnn import URLS

        return URLS
    if backend not in FILES:
        raise ValueError(f"emotion.structure.backend must be mediapipe, mtcnn or haar, not {backend!r}")
    return FILES[backend]


def ensure_files(models_dir: str | Path, backend: str) -> list[Path]:
    """Download the backend's model files that are missing (a few MB at most)."""
    from ..models import download

    out = []
    for name, urls in files_for(backend).items():
        dest, error = Path(models_dir) / name, None
        for url in urls:
            try:
                out.append(download(url, dest, quiet=dest.exists()))
                error = None
                break
            except Exception as e:  # next mirror
                error = e
        if error is not None:
            raise RuntimeError(f"{name}: download failed ({error})")
    return out


@dataclass
class FaceShape:
    box: tuple[float, float, float, float]               # x, y, w, h (frame pixels)
    points: np.ndarray                                    # (n, 2) frame pixels
    edges: list | None = None                             # index pairs to draw as a mesh
    parts: list = field(default_factory=list)             # (label, x, y, w, h) boxes (haar)
    metrics: dict = field(default_factory=dict)           # head pose, blendshapes ...

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


# ---------------------------------------------------------------- backends

class MediaPipeMesh:
    name = "mediapipe face mesh (478 points)"

    def __init__(self, models_dir: Path, max_faces: int = 2):
        import os

        os.environ.setdefault("GLOG_minloglevel", "2")
        from .. import winrt

        winrt.ensure_msvc_runtime()
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:
            raise RuntimeError("structure backend mediapipe needs the mediapipe package: pip install --no-deps "
                               "mediapipe==1.2.2 absl-py flatbuffers matplotlib sounddevice (docs/EMOTION.md)") from e
        self._mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(models_dir / "face_landmarker.task")), num_faces=int(max_faces),
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))
        c = vision.FaceLandmarksConnections
        self.edges = [(e.start, e.end) for e in c.FACE_LANDMARKS_TESSELATION]
        self.contours = [(e.start, e.end) for e in c.FACE_LANDMARKS_CONTOURS]

    def detect(self, img: np.ndarray) -> list[FaceShape]:
        import cv2

        h, w = img.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        out = []
        for i, lms in enumerate(res.face_landmarks):
            pts = np.array([(p.x * w, p.y * h) for p in lms], np.float32)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            m = {}
            if res.face_blendshapes and i < len(res.face_blendshapes):
                bs = {b.category_name: float(b.score) for b in res.face_blendshapes[i]}
                m["blink"] = round((bs.get("eyeBlinkLeft", 0) + bs.get("eyeBlinkRight", 0)) / 2, 2)
                m["jaw_open"] = round(bs.get("jawOpen", 0), 2)
                m["smile"] = round((bs.get("mouthSmileLeft", 0) + bs.get("mouthSmileRight", 0)) / 2, 2)
                m["brow_up"] = round(bs.get("browInnerUp", 0), 2)
                m["top"] = [[k, round(v, 2)] for k, v in sorted(bs.items(), key=lambda kv: -kv[1])
                            if k != "_neutral"][:5]
            if res.facial_transformation_matrixes and i < len(res.facial_transformation_matrixes):
                r = np.asarray(res.facial_transformation_matrixes[i])[:3, :3]
                m["pitch"] = round(math.degrees(math.atan2(r[2, 1], r[2, 2])), 1)
                m["yaw"] = round(math.degrees(math.asin(max(-1.0, min(1.0, -r[2, 0])))), 1)
                m["roll"] = round(math.degrees(math.atan2(r[1, 0], r[0, 0])), 1)
            out.append(FaceShape((float(x0), float(y0), float(x1 - x0), float(y1 - y0)), pts, self.edges, metrics=m))
        return out

    def close(self) -> None:
        self.lm.close()


class MtcnnPoints:
    name = "mtcnn (5 points)"

    def __init__(self, models_dir: Path, max_faces: int = 2, min_face: int = 60):
        from .mtcnn import MTCNN

        # MTCNN's image pyramid starts at min_face; webcam faces are large, and 20 px (its default) costs
        # ~0.2-0.5 s per 640 px frame in NumPy, 60 px a fraction of that
        self.net, self.max_faces = MTCNN(models_dir, min_face=min_face), int(max_faces)

    def detect(self, img: np.ndarray) -> list[FaceShape]:
        boxes, points = self.net.detect(img)
        out = []
        for b, p in list(zip(boxes, points))[:self.max_faces]:
            (lx, ly), (rx, ry) = sorted(map(tuple, p[:2]))
            out.append(FaceShape((float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])), p.astype(np.float32),
                                 [(0, 2), (1, 2), (2, 3), (2, 4), (3, 4), (0, 1)],
                                 metrics={"roll": round(math.degrees(math.atan2(ry - ly, rx - lx)), 1),
                                          "score": round(float(b[4]), 3)}))
        return out


class HaarParts:
    name = "opencv haar (face, eyes, smile)"

    def __init__(self, models_dir: Path, max_faces: int = 2):
        import cv2

        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("structure backend haar: OpenCV 5 keeps CascadeClassifier in the contrib build only; "
                               "replace opencv-python-headless with opencv-contrib-python-headless")
        self._cv2 = cv2
        self.face, self.eye, self.smile = (cv2.CascadeClassifier(str(models_dir / f)) for f in FILES["haar"])
        self.max_faces = int(max_faces)

    def detect(self, img: np.ndarray) -> list[FaceShape]:
        gray = self._cv2.equalizeHist(self._cv2.cvtColor(img, self._cv2.COLOR_BGR2GRAY))
        faces = self.face.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        out = []
        for x, y, w, h in sorted(faces, key=lambda f: -f[2] * f[3])[:self.max_faces] if len(faces) else []:
            roi = gray[y:y + h, x:x + w]
            parts = [("eye", x + ex, y + ey, ew, eh) for ex, ey, ew, eh in self.eye.detectMultiScale(roi[:h // 2], 1.1, 8)][:2]
            low = roi[h // 2:]
            parts += [("smile", x + sx, y + h // 2 + sy, sw, sh)
                      for sx, sy, sw, sh in self.smile.detectMultiScale(low, 1.7, 20, minSize=(w // 4, h // 10))][:1]
            pts = np.array([(px + pw / 2, py + ph / 2) for _, px, py, pw, ph in parts] or [(x + w / 2, y + h / 2)], np.float32)
            out.append(FaceShape((float(x), float(y), float(w), float(h)), pts, parts=parts,
                                 metrics={"eyes": sum(p[0] == "eye" for p in parts),
                                          "smiling": any(p[0] == "smile" for p in parts)}))
        return out


BACKENDS = {"mediapipe": MediaPipeMesh, "mtcnn": MtcnnPoints, "haar": HaarParts}


# ---------------------------------------------------------------- worker, movement and drawing

class StructureView:
    """Runs a backend on the latest frame in its own thread and keeps the drawn image and the numbers."""

    def __init__(self, scfg: dict, models_dir: str | Path, max_side: int = 800):
        self.backend_name = scfg.get("backend", "mediapipe")
        models_dir = Path(models_dir)
        ensure_files(models_dir, self.backend_name)
        extra = {"min_face": int(scfg.get("min_face_px", 60))} if self.backend_name == "mtcnn" else {}
        self.backend = BACKENDS[self.backend_name](models_dir, scfg.get("max_faces", 2), **extra)
        self.name = self.backend.name
        self.period = 1.0 / max(0.5, float(scfg.get("fps", 5)))
        self.detect_max_side = int(scfg.get("detect_max_side", 640))
        self.max_side = int(max_side)
        self.background = scfg.get("background", "dim")        # dark | dim | frame
        self.trail_s = float(scfg.get("trail_s", 3.0))
        self.ms: deque = deque(maxlen=60)
        self.jpeg: bytes | None = None
        self.seq = 0
        self.faces: list[dict] = []
        self.error: str | None = None
        self._prev: list[FaceShape] = []
        self._prev_t: float | None = None
        self._trails: list[deque] = []
        self._frame, self._frame_t = None, 0.0
        self._cv = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._work, name="structure", daemon=True)
        self._thread.start()

    def submit(self, img: np.ndarray, t: float) -> None:
        with self._cv:
            self._frame, self._frame_t = img, t
            self._cv.notify()

    def _work(self) -> None:
        last = -1e9
        while True:
            with self._cv:
                while not self._stop and (self._frame is None or time.perf_counter() - last < self.period):
                    self._cv.wait(timeout=max(0.005, self.period - (time.perf_counter() - last)))
                if self._stop:
                    return
                img, t, self._frame = self._frame, self._frame_t, None
            last = time.perf_counter()
            try:
                self.step(img, t)
            except Exception as e:  # never take the stream down
                self.error = f"{type(e).__name__}: {e}"

    def step(self, img: np.ndarray, t: float) -> list[FaceShape]:
        import cv2

        h, w = img.shape[:2]
        r = min(1.0, self.detect_max_side / max(h, w))
        small = cv2.resize(img, (int(w * r), int(h * r))) if r < 1 else img
        t0 = time.perf_counter()
        shapes = self.backend.detect(small)
        self.ms.append((time.perf_counter() - t0) * 1e3)
        for s in shapes:  # back to frame pixels
            s.points = s.points / r
            s.box = tuple(v / r for v in s.box)
            s.parts = [(lab, x / r, y / r, pw / r, ph / r) for lab, x, y, pw, ph in s.parts]
        self._motion(shapes, t)
        self.jpeg = self.draw(img, shapes)
        self.seq += 1
        self.faces = [{"box": [round(v) for v in s.box], "points": len(s.points), **s.metrics} for s in shapes]
        self.error = None
        return shapes

    def _motion(self, shapes: list[FaceShape], t: float) -> None:
        """Pair each face with the nearest one of the last pass; per-point velocity in px/s, and
        'motion' = mean point speed in face widths per second."""
        dt = None if self._prev_t is None else max(1e-3, t - self._prev_t)
        trails = []
        for s in shapes:
            cx, cy = s.center
            j = min(range(len(self._prev)), key=lambda k: math.dist(self._prev[k].center, (cx, cy)), default=None)
            prev = self._prev[j] if j is not None and math.dist(self._prev[j].center, (cx, cy)) < s.box[2] else None
            s.velocity = None
            if prev is not None and dt and self.backend_name == "haar":  # its parts come and go: use the centre
                s.metrics["motion"] = round(math.dist(prev.center, (cx, cy)) / dt / max(1.0, float(s.box[2])), 2)
            elif prev is not None and dt and prev.points.shape == s.points.shape:
                s.velocity = (s.points - prev.points) / dt
                s.metrics["motion"] = round(float(np.linalg.norm(s.velocity, axis=1).mean()) / max(1.0, float(s.box[2])), 2)
            trail = self._trails[j] if prev is not None and j < len(self._trails) else deque()
            trail.append((t, cx, cy))
            while trail and t - trail[0][0] > self.trail_s:
                trail.popleft()
            trails.append(trail)
        self._prev, self._prev_t, self._trails = shapes, t, trails

    def draw(self, img: np.ndarray, shapes: list[FaceShape]) -> bytes:
        import cv2

        from ..util import encode_jpeg, resize_max_side

        base = resize_max_side(img, self.max_side)
        s = base.shape[1] / img.shape[1]
        if self.background == "frame":
            out = base.copy()
        elif self.background == "dim":
            out = (base.astype(np.float32) * 0.25).astype(np.uint8)
        else:
            out = np.zeros_like(base)
        for k, sh in enumerate(shapes):
            pts = sh.points * s
            if sh.edges and len(pts) > 2:
                lines = [np.array([pts[a], pts[b]], np.int32) for a, b in sh.edges if a < len(pts) and b < len(pts)]
                cv2.polylines(out, lines, False, (120, 200, 120) if len(pts) > 100 else (90, 220, 255), 1, cv2.LINE_AA)
            for lab, x, y, pw, ph in sh.parts:
                col = {"eye": (255, 200, 80), "smile": (80, 200, 255)}.get(lab, (200, 200, 200))
                cv2.rectangle(out, (int(x * s), int(y * s)), (int((x + pw) * s), int((y + ph) * s)), col, 1)
                cv2.putText(out, lab, (int(x * s), int(y * s) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
            x, y, w, h = (v * s for v in sh.box)
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (110, 110, 110), 1)
            vel = getattr(sh, "velocity", None)
            step = max(1, len(pts) // 160)  # thin the mesh's 478 points for the motion lines
            for i in range(0, len(pts), step if len(pts) > 100 else 1):
                p = tuple(int(v) for v in pts[i])
                if vel is not None:
                    v = vel[i] * s
                    speed = min(1.0, float(np.hypot(*v)) / max(1.0, w * 2))  # 2 face widths/s = red
                    col = (int(255 * (1 - speed)), int(255 * (1 - speed)), 255)
                    q = (int(p[0] + v[0] * 0.15), int(p[1] + v[1] * 0.15))
                    if q != p:
                        cv2.line(out, p, q, col, 1, cv2.LINE_AA)
                cv2.circle(out, p, 1 if len(pts) > 100 else 3, (255, 255, 255), -1)
            if k < len(self._trails):
                trail = np.array([(cx * s, cy * s) for _, cx, cy in self._trails[k]], np.int32)
                if len(trail) > 1:
                    cv2.polylines(out, [trail], False, (0, 165, 255), 2, cv2.LINE_AA)
            m = sh.metrics
            label = "  ".join(f"{key} {m[key]}" for key in ("yaw", "pitch", "roll", "motion") if key in m)
            cv2.putText(out, label, (int(x), int(y + h) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        p50 = float(np.median(self.ms)) if self.ms else 0.0
        cv2.putText(out, f"{self.name}  {len(shapes)} face(s)  {p50:.0f} ms", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return encode_jpeg(out, 80)

    def state(self) -> dict:
        return {"backend": self.backend_name, "name": self.name, "seq": self.seq, "faces": self.faces,
                "ms": round(float(np.median(self.ms)), 1) if self.ms else None,
                "fps": round(1.0 / self.period, 1), "error": self.error}

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2)
        if hasattr(self.backend, "close"):
            self.backend.close()
