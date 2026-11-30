"""The emotion profile's live loop: camera -> faces -> deepface's emotion model -> smoothed per-face
emotions -> events, spoken check-ins and the streamed dashboard.

The same shape as the fall pipeline (edgewatch.pipeline), with faces instead of bodies:
  main loop    every frame: face detector (YuNet or Haar); face tracks; each face classified up to
               classify_fps times a second (all faces in one batch); smoothing and events; the
               annotated frame for the stream. Everything here runs in milliseconds, so no worker
               thread is needed for the emotions themselves.
  describer    optional (emotion.describe.vlm): a worker thread asks the VLM to describe the person
               on emotion events and every every_s, and answers /ask questions about the live frame.
Outputs: dashboard and API (edgewatch.api, web/emotion.html), runs/<time>-emotion/*.jsonl (text only,
no images), spoken check-ins in the browser.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import numpy as np

from ..camera import open_camera
from ..events import Event
from ..util import JsonlWriter, RateMeter, encode_jpeg, resize_max_side, summarize
from .classifier import EMOTIONS, NEGATIVE, make_classifier
from .faces import face_crop, make_detector
from .person import PersonCheck
from .tracking import FaceTracker

# BGR colours per emotion for the stream overlay (the dashboard uses the same hues)
COLORS = {"angry": (60, 60, 230), "disgust": (60, 160, 60), "fear": (190, 90, 170), "happy": (40, 210, 245),
          "sad": (210, 130, 50), "surprise": (40, 150, 255), "neutral": (190, 190, 190),
          "contempt": (150, 110, 70)}
FEELING = {"angry": "upset", "disgust": "uncomfortable", "fear": "worried", "sad": "sad", "contempt": "displeased"}
CHECKIN = "{name}you seem {feeling}. Is everything alright?"
DESCRIBE_PROMPT = ("This is a frame from a home camera. In one short sentence, describe the person's facial "
                   "expression and what they are doing.")


class EmotionPipeline:
    def __init__(self, settings, source=None, loop: bool = False, run_dir: str | Path | None = None,
                 vlm_name: str | None = None, structure: str | None = None):
        """structure: switch the facial structure view on with this backend (mediapipe | mtcnn | haar),
        overriding emotion.structure."""
        cfg = settings.pipeline
        self.settings = settings
        self.ecfg = ecfg = cfg.get("emotion", {}) or {}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_dir = Path(run_dir) if run_dir else settings.path(cfg.get("logging", {}).get("dir", "runs")) / f"{stamp}-emotion"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logs = {n: JsonlWriter(self.run_dir / f"{n}.jsonl") for n in ("events", "emotions", "perf", "descriptions")}
        self.models_dir = settings.path(ecfg.get("models_dir", "models/emotion"))
        self.camera = open_camera(cfg.get("camera", {}), source, loop=loop)
        self.source_name = getattr(self.camera, "name", str(source))
        import cv2

        dcfg = ecfg.get("describe", {}) or {}
        name = vlm_name or dcfg.get("vlm")
        describe = bool(name) and str(name).lower() not in ("none", "off")
        threads = ecfg.get("opencv_threads", "auto")
        # measured on a 4-core laptop: YuNet 30 ms/frame with 4 threads, 38 ms with 2; a VLM needs 3 cores
        scfg_on = bool((ecfg.get("structure") or {}).get("enabled")) or bool(structure)
        # a VLM needs 3 cores; the structure view's thread about one
        cv2.setNumThreads(int(threads) if str(threads) != "auto" else (1 if describe else 2 if scfg_on else 4))
        self.detector = make_detector(ecfg, self.models_dir)
        self.model = make_classifier(ecfg, self.models_dir, root=settings.root)
        self.tracker = FaceTracker(ecfg, labels=getattr(self.model, "labels", EMOTIONS))
        self.min_face_px = int(ecfg.get("min_face_px", 40))
        self.align = bool(ecfg.get("align", True))
        self.expand = int(ecfg.get("expand_percentage", 0))
        self.cls_period = 1.0 / max(0.1, float(ecfg.get("classify_fps", 15)))
        self.timeline_s = float(ecfg.get("timeline_s", 120))
        stream = cfg.get("stream", {}) or {}
        self.stream_period = 1.0 / float(stream.get("fps", 15))
        self.stream_max_side = int(stream.get("max_side", 800))
        self.voice_cfg = (cfg.get("incident", {}) or {}).get("voice", {}) or {}
        self.now_t, self._t0 = 0.0, None
        self.frames_seen, self.finished = 0, False
        self.fps = RateMeter(5.0)
        self.det_ms: deque = deque(maxlen=300)
        self.emo_ms: deque = deque(maxlen=300)
        self.recent_events: deque = deque(maxlen=20)
        # (t, face id, dominant emotion, confidence) of the largest face in view, once a second; None when nobody is
        self.timeline: deque = deque(maxlen=int(self.timeline_s) + 5)
        self.prompts: deque = deque(maxlen=10)
        self.counts: dict[str, int] = {}
        self.faces_seen = 0
        self.frames_with_face = 0
        self._last_stream, self._last_perf, self._last_log = -1e9, -1e9, -1e9
        self._frame_cv = threading.Condition()
        self._frame_jpeg: bytes | None = None
        self._frame_seq = 0
        self._latest_img = None
        # The wall time the camera's read() returned the frame step() last got (camera.Frame.wall), not when the
        # camera captured it: a frame that waited in the V4L2 buffer is older than now_wall - frame_wall says
        self._frame_wall: float | None = None
        self._frame_size: list[int] | None = None  # [w, h] of that frame: the real picture, which iro tracks faces in
        # Live cameras only: frames that arrived more than 1.5 frame periods after the one before (by frame.t),
        # i.e. frames lost between the camera and us. None when camera.fps is unset or the source is a video file,
        # where `dropped` counts them instead.
        cam_fps = (cfg.get("camera") or {}).get("fps")
        live = not str(self.source_name).startswith("file:")
        self._late_gap: float | None = 1.5 / float(cam_fps) if cam_fps and live else None
        self.late: int | None = 0 if self._late_gap else None
        self._prev_frame_t: float | None = None
        self._stop = threading.Event()
        self.describer = Describer(settings, name, dcfg, self) if describe else None
        scfg = dict(ecfg.get("structure") or {})
        if structure:
            scfg.update(enabled=True, backend=structure)
        self.structure = None
        if scfg.get("enabled"):
            from .structure import StructureView

            self.structure = StructureView(scfg, self.models_dir, self.stream_max_side)
        pcfg = ecfg.get("person_check") or {}
        self.person = (PersonCheck(pcfg, settings.path(pcfg.get("model", "models/yolo/yolov8n_320.onnx")))
                       if pcfg.get("enabled") else None)

    # ------------------------------------------------------------ main loop
    def run(self, max_seconds: float | None = None) -> dict:
        wall0 = time.perf_counter()
        try:
            while not self._stop.is_set():
                if max_seconds is not None and time.perf_counter() - wall0 > max_seconds:
                    break
                frame = self.camera.read()
                if frame is None:
                    break
                if self._late_gap is not None:
                    if self._prev_frame_t is not None and frame.t - self._prev_frame_t > self._late_gap:
                        self.late += 1
                    self._prev_frame_t = frame.t
                self.step(frame.image, frame.t)
                self._frame_wall = frame.wall  # after step(): the state now describes this frame
                h, w = frame.image.shape[:2]
                self._frame_size = [int(w), int(h)]
        finally:
            self.finished = True
            self.camera.close()
            if hasattr(self.detector, "close"):  # MediaPipe holds a native graph and threads
                self.detector.close()
            if self.structure:
                self.structure.close()
            if self.person:
                self.person.close()
            if self.describer:
                self.describer.close()
            for w in self.logs.values():
                w.close()
        return self.summary()

    def step(self, img: np.ndarray, frame_t: float) -> list[Event]:
        """One frame: detect, track, classify the faces that are due, update events and the stream."""
        if self._t0 is None:
            self._t0 = frame_t
        t = self.now_t = frame_t - self._t0
        self.frames_seen += 1
        self.fps.tick()
        self._latest_img = img
        if self.structure:  # its own thread; it takes the newest frame when it is free
            self.structure.submit(img, t)
        if self.person:  # its own thread; the frame is never modified after this
            self.person.submit(img, t)
        t0 = time.perf_counter()
        faces = [f for f in self.detector.detect(img) if min(f.box[2], f.box[3]) >= self.min_face_px]
        self.det_ms.append((time.perf_counter() - t0) * 1e3)
        self.frames_with_face += bool(faces)
        pairs = self.tracker.match(faces, t)
        due = [(tr, f) for tr, f in pairs if self.tracker.due(tr, t, self.cls_period)]
        own_crop = getattr(self.model, "crop", None)  # a classifier may align its own crop (MobileFaceNet)
        crops = [(tr, own_crop(img, f) if own_crop else face_crop(img, f, self.expand, self.align)) for tr, f in due]
        crops = [(tr, c) for tr, c in crops if c.size and min(c.shape[:2]) >= 8]
        events: list[Event] = []
        if crops:
            t1 = time.perf_counter()
            probs = self.model.predict([c for _, c in crops])
            self.emo_ms.append((time.perf_counter() - t1) * 1e3)
            for (tr, _), p in zip(crops, probs):
                events += self.tracker.classified(tr, p, t)
        events += self.tracker.lifecycle(t)
        for ev in events:
            self._on_event(ev)
        if t - self._last_log >= 1.0:  # once a second: the dashboard timeline, and one log line per face
            self._last_log = t
            p = self.tracker.primary(t)
            self.timeline.append((round(t, 2), p.id if p else None, p.dominant if p else None,
                                  None if p is None or p.confidence() is None else round(p.confidence(), 3)))
            for tr in self.tracker.visible(t):
                if tr.probs is not None:
                    self.logs["emotions"].write({"t": round(t, 2), "face": tr.id, "dominant": tr.dominant,
                                                 "probs": {k: round(float(p), 4) for k, p in zip(self.tracker.labels, tr.probs)}})
        if t - self._last_perf >= 5.0:
            self._last_perf = t
            row = {"t": round(t, 1), "fps": round(self.fps.rate(), 2), "det_ms": summarize(list(self.det_ms)),
                   "emo_ms": summarize(list(self.emo_ms)), "faces": len(self.tracker.visible(t))}
            if self.person:
                row["person_ms"] = summarize(list(self.person.ms))
            self.logs["perf"].write(row)
        if self.describer:
            self.describer.maybe_periodic(t)
        if t - self._last_stream >= self.stream_period:
            self._last_stream = t
            self._publish(img, t)
        return events

    # ------------------------------------------------------------ events
    def _on_event(self, ev: Event) -> None:
        self.counts[ev.type] = self.counts.get(ev.type, 0) + 1
        d = ev.details
        if ev.type == "face_entered":
            self.faces_seen += 1
            text = f"face #{ev.track_id} in view"
        elif ev.type == "face_left":
            text = f"face #{ev.track_id} left after {d.get('seen_s', 0):.0f} s" + (f" ({d['last']})" if d.get("last") else "")
        elif ev.type == "emotion_change":
            text = f"#{ev.track_id} {d.get('from') or 'start'} -> {d['to']} ({d['confidence']:.0%})"
        elif ev.type == "checkin":
            streak = d.get("streak") or [d["emotion"]]
            text = f"#{ev.track_id} negative for {d['for_s']:.0f} s ({', then '.join(streak)}): check-in"
            self._prompt(ev)
        else:
            text = ev.type
        row = {"type": ev.type, "t": round(ev.t, 2), "face": ev.track_id, "text": text, "details": d}
        self.recent_events.append(row)
        self.logs["events"].write(row)
        print(f"[edgewatch] {ev.t:6.1f}s {text}", flush=True)
        if self.describer and ev.type in ("emotion_change", "checkin"):
            self.describer.request(f"{ev.type} on face #{ev.track_id}")

    def _prompt(self, ev: Event) -> None:
        if not self.voice_cfg.get("enabled", True):
            return
        name = (self.voice_cfg.get("name") or "").strip()
        text = CHECKIN.format(name=f"{name}, " if name else "", feeling=FEELING.get(ev.details["emotion"], "upset"))
        text = text[0].upper() + text[1:]
        self.prompts.append({"text": text, "t": round(ev.t, 2), "wall": time.time(), "face": ev.track_id})

    # ------------------------------------------------------------ stream
    def _publish(self, img: np.ndarray, t: float) -> None:
        import cv2

        from ..pipeline import _caption, _text

        out = resize_max_side(img, self.stream_max_side).copy()
        s = out.shape[1] / img.shape[1]
        for tr in self.tracker.visible(t):
            x, y, w, h = (int(v * s) for v in tr.box)
            color = COLORS.get(tr.dominant, (230, 230, 230))
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"#{tr.id} " + (f"{tr.dominant} {tr.confidence():.0%}" if tr.dominant else "reading...")
            _text(out, label, (x, max(16, y - 6)), 0.55, color, bg=True)
            if tr.eyes and self.align:
                for ex, ey in tr.eyes:
                    cv2.circle(out, (int(ex * s), int(ey * s)), 2, color, -1)
        _text(out, f"t {t:5.1f}s  {self.fps.rate():4.1f} fps  faces {len(self.tracker.visible(t))}  "
                   f"det {self._p50(self.det_ms):.0f} ms  emotion {self._p50(self.emo_ms):.1f} ms", (8, 18), 0.48,
              (255, 255, 255), bg=True)
        if self.prompts and time.time() - self.prompts[-1]["wall"] < 8:
            _caption(out, self.prompts[-1]["text"])
        jpeg = encode_jpeg(out, 80)
        with self._frame_cv:
            self._frame_jpeg = jpeg
            self._frame_seq += 1
            self._frame_cv.notify_all()

    def structure_frame(self) -> bytes | None:
        return self.structure.jpeg if self.structure else None

    def wait_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._frame_cv:
            if self._frame_seq <= last_seq:
                self._frame_cv.wait(timeout)
            return (self._frame_jpeg, self._frame_seq) if self._frame_seq > last_seq else (None, last_seq)

    @staticmethod
    def _p50(values) -> float:
        v = summarize(list(values)[-60:])["p50"]
        return 0.0 if v != v else v

    # ------------------------------------------------------------ dashboard / API
    def state(self) -> dict:
        t = self.now_t
        vis = sorted(self.tracker.visible(t), key=lambda tr: -tr.area)
        primary = vis[0] if vis else None
        fw = self._frame_wall
        return {"now_wall": time.time(),
                "frame_wall": None if fw is None else round(fw, 3),
                "frame_size": self._frame_size, "camera_mode": getattr(self.camera, "mode", None),
                "t": round(t, 2), "source": self.source_name, "finished": self.finished,
                "frames": self.frames_seen, "dropped": getattr(self.camera, "dropped", 0), "fps": round(self.fps.rate(), 1),
                "detector": self.detector.name, "classifier": self.model.name,
                "vlm": self.describer.name if self.describer else None,
                "det_ms": round(self._p50(self.det_ms), 1), "emo_ms": round(self._p50(self.emo_ms), 2),
                "faces": [tr.to_dict(t) for tr in vis], "primary": primary.id if primary else None,
                "timeline": [list(x) for x in self.timeline if t - x[0] <= self.timeline_s],
                "events": list(self.recent_events), "prompts": list(self.prompts),
                "description": self.describer.last if self.describer else None,
                "structure": self.structure.state() if self.structure else None,
                "person": self.person.state(t) if self.person else None,
                "capped": getattr(self.camera, "capped", 0),
                "late": self.late,
                "emotions": list(self.tracker.labels), "negative": list(self.tracker.negative),
                "settings": {"smoothing_s": self.tracker.smoothing_s, "hold_s": self.tracker.hold_s,
                             "checkin_after_s": self.tracker.checkin_after_s, "classify_fps": round(1 / self.cls_period, 1),
                             "timeline_s": self.timeline_s, "score_threshold": self.ecfg.get("score_threshold"),
                             "min_face_px": self.min_face_px, "opencv_threads": self.ecfg.get("opencv_threads", "auto"),
                             "camera_fps": (self.settings.pipeline.get("camera") or {}).get("fps"),
                             "camera_fourcc": (self.settings.pipeline.get("camera") or {}).get("fourcc"),
                             "enforce_fps": bool((self.settings.pipeline.get("camera") or {}).get("enforce_fps", False))}}

    def status(self) -> dict:
        st = self.state()
        return {k: st[k] for k in ("t", "source", "finished", "frames", "fps", "det_ms", "emo_ms", "primary")} | \
            {"faces": [{k: f[k] for k in ("id", "dominant", "confidence", "for_s")} for f in st["faces"]]}

    def ask(self, question: str, offsets=None, decide: bool = False, timeout_s: float = 300) -> dict:
        if not self.describer:
            raise RuntimeError("no VLM configured: set emotion.describe.vlm (e.g. lfm25-vl-450m-ort-q4-vq8)")
        return self.describer.ask(question).result(timeout=timeout_s)

    def summary(self) -> dict:
        return {"run_dir": str(self.run_dir), "frames": self.frames_seen, "faces_seen": self.faces_seen,
                "events": dict(self.counts), "detector": self.detector.name, "classifier": self.model.name,
                "detector_ms": summarize(list(self.det_ms)), "emotion_ms": summarize(list(self.emo_ms)),
                "dropped_frames": getattr(self.camera, "dropped", 0),
                "descriptions": self.describer.n if self.describer else None,
                "person_calls": self.person.calls if self.person else 0,
                "person_ms": summarize(list(self.person.ms)) if self.person else None}

    def stop(self) -> None:
        self._stop.set()


class Describer:
    """Optional VLM on a worker thread: one description at a time, the latest request wins."""

    def __init__(self, settings, name: str, dcfg: dict, pipe: EmotionPipeline):
        from ..vlm import open_vlm

        self.handle = open_vlm(settings.vlm_spec(name), settings, threads=dcfg.get("threads", 3),
                               manage=dcfg.get("manage_server", True), log_dir=pipe.run_dir)
        self.name = name
        self.pipe = pipe
        self.every_s = float(dcfg.get("every_s", 20))
        self.max_side = int(dcfg.get("image_max_side", 384))
        self.max_tokens = int(dcfg.get("max_tokens", 48))
        self.last: dict | None = None
        self.n = 0
        self._next_t = 0.0
        self._cv = threading.Condition()
        self._jobs: list = []
        self._stop = False
        self._thread = threading.Thread(target=self._work, name="describer", daemon=True)
        self._thread.start()

    def maybe_periodic(self, t: float) -> None:
        if self.every_s > 0 and t >= self._next_t:
            self._next_t = t + self.every_s
            self.request("periodic")

    def request(self, why: str) -> None:
        with self._cv:
            self._jobs = [j for j in self._jobs if j[0] == "ask"] + [("describe", why, None)]
            self._cv.notify()

    def ask(self, question: str) -> Future:
        fut: Future = Future()
        with self._cv:
            self._jobs.insert(0, ("ask", question, fut))
            self._cv.notify()
        return fut

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._jobs and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                kind, text, fut = self._jobs.pop(0)
            img, t = self.pipe._latest_img, self.pipe.now_t
            if img is None:
                if fut:
                    fut.set_exception(RuntimeError("no frame yet"))
                continue
            jpeg = encode_jpeg(img, 85, self.max_side)
            prompt = DESCRIBE_PROMPT if kind == "describe" else f"{text}\n(Home camera frame, now.)"
            try:
                res = self.handle.client.chat([jpeg], prompt, max_tokens=self.max_tokens if kind == "describe" else 160,
                                              temperature=0.0)
            except Exception as e:  # never take the stream down
                if fut:
                    fut.set_exception(e)
                continue
            if kind == "describe":
                self.last = {"text": res.text.strip(), "t": round(t, 2), "wall": time.time(), "why": text,
                             "ms": round(res.total_ms or 0), "error": res.error}
                self.n += 1
                self.pipe.logs["descriptions"].write(self.last)
            elif fut:
                fut.set_result({"question": text, "answer": res.text, "frames_t": [round(t, 2)], "vlm": res.to_dict()})

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=2)
        self.handle.close()
