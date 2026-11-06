"""The live pipeline.

Main loop (camera rate): capture -> YOLO-nano (Hailo/CPU) -> tracker -> buffer -> event rules.
Worker thread (on demand): event -> keyframes -> VLM -> evidence -> OpenJev -> incident state.
The worker never blocks perception; while a VLM runs, the detector keeps measuring the scene,
and the benchmark records how much the detector's frame rate drops (CPU contention).
"""
from __future__ import annotations

import heapq
import itertools
import shlex
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import httpx

from .buffer import FrameBuffer
from .camera import open_camera
from .decision.state import IncidentManager
from .events import CameraMotionMonitor, Event, EventDetector
from .perception import IoUTracker, make_detector
from .util import JsonlWriter, RateMeter, mono, summarize


class Pipeline:
    def __init__(self, settings, source=None, run_dir: str | Path | None = None, show: bool = False,
                 semantic: bool = True, vlm_name: str | None = None, loop: bool = False):
        self.settings = settings
        cfg = settings.pipeline
        self.cfg = cfg
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_dir = Path(run_dir) if run_dir else settings.path(cfg.get("logging", {}).get("dir", "runs")) / f"{stamp}-live"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.camera = open_camera(cfg.get("camera", {}), source, loop=loop)
        dcfg = cfg.get("detector", {})
        self.detector = make_detector(dcfg, settings)
        self.every_n = max(1, int(dcfg.get("every_n_frames", 1)))
        tcfg = cfg.get("tracker", {})
        self.tracker = IoUTracker(tcfg.get("iou_threshold", 0.3), tcfg.get("max_missed_s", 1.0),
                                  tcfg.get("history_s", 6.0), tcfg.get("min_hits", 3),
                                  high_score=dcfg.get("score_threshold", 0.45),
                                  low_score=dcfg.get("low_score_threshold", dcfg.get("score_threshold", 0.45)),
                                  max_missed_low_s=tcfg.get("max_missed_low_s", 15.0))
        ecfg = cfg.get("events", {})
        self.events = EventDetector(ecfg)
        cm = ecfg.get("camera_moved", {})
        self.cam_monitor = CameraMotionMonitor(cm.get("shift_px", 12), cm.get("check_every_s", 1.0),
                                               cm.get("suppress_s", 3.0)) if cm.get("enabled", True) else None
        b = cfg.get("buffer", {})
        self.buffer = FrameBuffer(b.get("window_s", 20), b.get("fps", 10), b.get("jpeg_quality", 85), b.get("max_side", 768))
        self.logs = {n: JsonlWriter(self.run_dir / f"{n}.jsonl") for n in ("events", "analyses", "incidents", "perf")}
        self.incidents = IncidentManager(cfg.get("incident", {}), on_change=self._incident_changed)
        self.notify_cfg = cfg.get("incident", {}).get("notify", {}) or {}
        scfg = cfg.get("semantic", {})
        self.semantic_types = set(scfg.get("on_events", []))
        self.offsets = [float(x) for x in scfg.get("keyframe_offsets", [-3.0, -1.0, 0.0, 1.0])]
        self.recheck_every_s = float(scfg.get("recheck_every_s", 15))
        self.semantic = None
        if semantic and scfg.get("enabled", True):
            from .semantic import SemanticEngine

            self.semantic = SemanticEngine(settings, vlm_name, log_dir=self.run_dir)
        self.show = show
        self.now_t = 0.0
        self._jobs: list = []
        self._seq = itertools.count()
        self._pending: set = set()
        self._cv = threading.Condition()
        self._busy = False
        self._draining = False
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._work, name="semantic", daemon=True)
        self.fps = RateMeter(5.0)
        self.det_ms: list[float] = []
        self.det_ms_during_vlm: list[float] = []
        self.latest_tracks: list = []
        self.frames_seen = 0
        self.analyses = 0

    # ------------------------------------------------------------ main loop

    def run(self, max_seconds: float | None = None, drain_timeout_s: float = 120.0) -> dict:
        self._worker.start()
        t_start = mono()
        last_perf = -1e9
        perf_every = float(self.cfg.get("logging", {}).get("perf_every_s", 5))
        try:
            while not self._stop.is_set():
                frame = self.camera.read()
                if frame is None:
                    break
                self.frames_seen += 1
                self.now_t = frame.t
                if frame.index % self.every_n == 0:
                    res = self.detector.detect(frame.image)
                    (self.det_ms_during_vlm if self._busy else self.det_ms).append(res.total_ms)
                    self.fps.tick(mono())
                    tracks, removed = self.tracker.update(res.detections, frame.t)
                    self.latest_tracks = tracks
                    evs = []
                    if self.cam_monitor:
                        moved = self.cam_monitor.update(frame.image, frame.t)
                        if moved:
                            evs.append(moved)
                            self.tracker.tracks.clear()
                            self.events.reset()
                    if not (self.cam_monitor and self.cam_monitor.suppressed(frame.t)):
                        evs += self.events.update(tracks, removed, frame.t, self.tracker.missing())
                    for ev in evs:
                        self._on_event(ev)
                    self.incidents.tick(frame.t)
                self.buffer.offer(frame, self.latest_tracks)
                with self._cv:
                    self._cv.notify_all()
                if frame.t - last_perf >= perf_every:
                    last_perf = frame.t
                    self._log_perf(frame.t)
                if self.show and not self._show(frame):
                    break
                if max_seconds is not None and mono() - t_start >= max_seconds:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            self._drain(drain_timeout_s)
            self.close()
        return self.summary()

    def _on_event(self, ev: Event) -> None:
        self.logs["events"].write(ev.to_dict())
        self.incidents.on_event(ev)
        if self.semantic and ev.type in self.semantic_types:
            self.submit(ev)

    def submit(self, ev: Event, future: Future | None = None) -> None:
        key = (ev.type, ev.track_id)
        ahead = max([0.0] + [o for o in self.offsets if o > 0]) if ev.type not in ("query",) else 0.0
        with self._cv:
            if future is None and key in self._pending:
                return
            self._pending.add(key)
            heapq.heappush(self._jobs, (ev.t + ahead, -ev.priority, next(self._seq), ev, future))
            self._cv.notify_all()

    # ------------------------------------------------------------ worker

    def _next_job(self):
        with self._cv:
            while not self._stop.is_set():
                if self._jobs and (self._draining or self._jobs[0][0] <= self.now_t):
                    job = heapq.heappop(self._jobs)
                    self._pending.discard((job[3].type, job[3].track_id))
                    self._busy = True
                    return job
                self._cv.wait(timeout=0.1)
        return None

    def _work(self) -> None:
        while True:
            job = self._next_job()
            if job is None:
                return
            _, _, _, ev, future = job
            try:
                result = self._run_job(ev)
                if future is not None:
                    future.set_result(result)
            except Exception as e:  # keep the worker alive
                self.logs["analyses"].write({"event": ev.to_dict(), "error": f"{type(e).__name__}: {e}"})
                if future is not None:
                    future.set_exception(e)
            finally:
                with self._cv:
                    self._busy = False
                    self._cv.notify_all()

    def _run_job(self, ev: Event) -> dict:
        if ev.type == "query":
            frames = self.buffer.at_offsets(ev.t, ev.details.get("offsets", [-2.0, 0.0]))
            if ev.details.get("decide"):
                result = self.semantic.analyze(ev, frames)
            else:
                return self.semantic.ask(ev.details["question"], frames, ev.t)
        else:
            frames = self.buffer.at_offsets(ev.t, self.offsets)
            if not frames:
                return {}
            result = self.semantic.analyze(ev, frames)
        result["t_done"] = self.now_t
        result["event_to_decision_s"] = self.now_t - ev.t
        self.analyses += 1
        self.logs["analyses"].write(result)
        inc = self.incidents.on_decision(ev, result.get("summary") or {}, self.now_t) if result.get("summary") else None
        if inc is not None and inc.open and not self._draining and self.recheck_every_s > 0:
            aspect = self.latest_tracks[0].aspect if self.latest_tracks else None
            self.submit(Event("recheck", self.now_t + self.recheck_every_s, ev.track_id,
                              {"since_open_s": self.now_t + self.recheck_every_s - inc.opened_t, "aspect": aspect}))
        return result

    def ask(self, question: str, offsets=(-2.0, 0.0), decide: bool = False, timeout_s: float = 300) -> dict:
        if not self.semantic:
            raise RuntimeError("semantic layer is disabled")
        fut: Future = Future()
        self.submit(Event("query", self.now_t, None, {"question": question, "offsets": list(offsets), "decide": decide}), fut)
        return fut.result(timeout=timeout_s)

    def _drain(self, timeout_s: float) -> None:
        if not self._worker.is_alive():
            return
        t0 = time.time()
        with self._cv:
            self._draining = True
            self._cv.notify_all()
        while time.time() - t0 < timeout_s:
            with self._cv:
                if not self._jobs and not self._busy:
                    break
            time.sleep(0.1)
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._worker.join(timeout=5)

    # ------------------------------------------------------------ outputs

    def _incident_changed(self, inc, why: str) -> None:
        rec = {"t": self.now_t, "why": why, **inc.to_dict()}
        self.logs["incidents"].write(rec)
        msg = f"Incident {inc.id} {inc.status}{' (' + inc.resolution + ')' if inc.resolution else ''}: {why}"
        print(f"[edgewatch] {msg}", flush=True)
        url, cmd = self.notify_cfg.get("webhook_url"), self.notify_cfg.get("command")
        if url:
            threading.Thread(target=_post_quietly, args=(url, rec), daemon=True).start()
        if cmd:
            threading.Thread(target=_run_quietly, args=(cmd.replace("{message}", msg),), daemon=True).start()

    def _log_perf(self, t: float) -> None:
        det = summarize(self.det_ms[-300:])
        self.logs["perf"].write({"t": t, "fps": round(self.fps.rate(), 2), "det_ms_p50": det["p50"], "det_ms_p95": det["p95"],
                                 "tracks": len(self.latest_tracks), "buffer": len(self.buffer), "jobs": len(self._jobs),
                                 "vlm_busy": self._busy, "cpu_temp_c": cpu_temp_c()})

    def status(self) -> dict:
        inc = self.incidents.current
        return {"t": self.now_t, "fps": round(self.fps.rate(), 2), "frames": self.frames_seen,
                "tracks": [tr.to_dict() for tr in self.latest_tracks], "jobs_pending": len(self._jobs),
                "vlm_busy": self._busy, "analyses": self.analyses, "incident": inc.to_dict() if inc else None,
                "detector": getattr(self.detector, "name", "?"), "vlm": self.semantic.vlm_name if self.semantic else None}

    def summary(self) -> dict:
        return {"run_dir": str(self.run_dir), "frames": self.frames_seen, "analyses": self.analyses,
                "detector_ms": summarize(self.det_ms), "detector_ms_during_vlm": summarize(self.det_ms_during_vlm),
                "incidents": [i.to_dict() for i in self.incidents.incidents]}

    def _show(self, frame) -> bool:
        import cv2

        img = frame.image.copy()
        for tr in self.latest_tracks:
            x1, y1, x2, y2 = (int(v) for v in tr.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(img, f"#{tr.id} {tr.aspect:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        inc = self.incidents.current
        txt = f"fps {self.fps.rate():.1f}  vlm {'busy' if self._busy else 'idle'}  incident {inc.status if inc else '-'}"
        cv2.putText(img, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("edgewatch", img)
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    def close(self) -> None:
        for closer in (getattr(self.camera, "close", None), getattr(self.detector, "close", None),
                       getattr(self.semantic, "close", None)):
            try:
                if closer:
                    closer()
            except Exception:
                pass
        for w in self.logs.values():
            w.close()


def cpu_temp_c() -> float | None:
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def _post_quietly(url: str, payload: dict) -> None:
    try:
        httpx.post(url, json=payload, timeout=10)
    except httpx.HTTPError:
        pass


def _run_quietly(cmd: str) -> None:
    try:
        subprocess.run(shlex.split(cmd), timeout=60, check=False)
    except Exception:
        pass
