"""The live pipeline.

Main loop (camera rate): capture -> YOLO-nano (Hailo/CPU) -> tracker -> buffer -> event rules,
plus an annotated stream frame ~12 times a second for the dashboard.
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
from collections import deque
from concurrent.futures import Future
from pathlib import Path

import httpx

from .buffer import FrameBuffer
from .camera import open_camera
from .decision.state import IncidentManager
from .events import PRIORITY, CameraMotionMonitor, Event, EventDetector
from .perception import IoUTracker, make_detector
from .util import JsonlWriter, RateMeter, encode_jpeg, mono, resize_max_side, summarize

VOICE = {"confirmed": "{name}are you okay? Have you fallen? Please say whether you need help.",
         "escalated": "{name}I have not heard a response. A real deployment would contact your family now.",
         "recovered": "{name}I see you got back up. Are you hurt?"}


class Pipeline:
    def __init__(self, settings, source=None, run_dir: str | Path | None = None, show: bool = False,
                 semantic: bool = True, vlm_name: str | None = None, loop: bool = False, vlm_handle=None):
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
        self.det_max_fps = float(dcfg.get("max_fps", 0) or 0)  # 0 = as often as frames arrive
        # detector.idle: overrides for a second, faster session used while the VLM is idle (all cores);
        # the base session (fewer threads) runs while the VLM works, so the two do not fight
        idle = {k: v for k, v in (dcfg.get("idle") or {}).items()}
        self.det_max_fps_idle = float(idle.pop("max_fps", 0) or self.det_max_fps)
        # someone started moving down: stop a background scene check and hold new ones back for a while
        self._motion_t = -1e9
        self.motion_quiet_s = float((cfg.get("events", {}).get("motion_alarm") or {}).get("quiet_s", 3.0))
        self.detector_idle = make_detector({**dcfg, **idle}, settings) if idle else None
        self._last_det = -1e9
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
        icfg = cfg.get("incident", {})
        self.incidents = IncidentManager(icfg, on_change=self._incident_changed)
        self.notify_cfg = icfg.get("notify", {}) or {}
        self.voice_cfg = icfg.get("voice", {}) or {}
        self.open_threshold = float(icfg.get("open_threshold", 0.6))
        self.question_meta = {}
        for qid, q in settings.questions.get("questions", {}).items():
            meta = {"type": q["type"], "instructions": q.get("instructions")}
            if q["type"] == "choice":
                meta["options"] = list(q["criteria"])
            elif q["type"] == "score":
                meta["levels"] = list(q["criteria"])
            self.question_meta[qid] = meta
        scfg = cfg.get("semantic", {})
        self.semantic_types = set(scfg.get("on_events", []))
        self.offsets = [float(x) for x in scfg.get("keyframe_offsets", [-3.0, -1.0, 0.0, 1.0])]
        # scene checks look back only; small VLMs describe the latest frame best ([0.0])
        self.periodic_offsets = [float(x) for x in scfg.get("periodic_offsets") or [o for o in self.offsets if o <= 0]
                                 or [0.0]]
        self.recheck_every_s = float(scfg.get("recheck_every_s", 15))
        # the latest descent's measurements, for the VLM-direct fallback (semantic.apply_motion): used
        # while an incident is open, otherwise for max_age_s after the descent
        self._last_descent: Event | None = None
        self.motion_max_age_s = float((scfg.get("direct_motion") or {}).get("max_age_s", 30))
        # periodic checks: refresh the description; decide too only when that is cheap (auto = OpenJev is up)
        self.periodic_decisions = scfg.get("periodic_decisions", "auto")
        self.semantic = None
        if semantic and scfg.get("enabled", True):
            from .semantic import SemanticEngine

            self.semantic = SemanticEngine(settings, vlm_name, log_dir=self.run_dir, handle=vlm_handle)
        stream = cfg.get("stream", {})
        self.stream_period = 1.0 / float(stream.get("fps", 12))
        self.stream_max_side = int(stream.get("max_side", 800))
        self.show = show
        self.now_t = 0.0
        self._jobs: list = []
        self._seq = itertools.count()
        self._pending: set = set()
        self._cv = threading.Condition()
        self._busy = False
        self._busy_since: float | None = None
        self._current_type: str | None = None
        self._preempt = threading.Event()
        # keyframes pinned per job as soon as they exist: a slow VLM must not lose its evidence to the
        # rolling buffer (the demo's "no witnessed lowering in this window", one level down)
        self._pinned: dict[int, list] = {}
        self._draining = False
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._work, name="semantic", daemon=True)
        self._frame_cv = threading.Condition()
        self._frame_jpeg: bytes | None = None
        self._frame_seq = 0
        self._last_stream = -1e9
        self._last_frame = None  # redrawn when an incident changes after the source has ended
        self.fps = RateMeter(5.0)
        self.det_ms: list[float] = []
        self.det_ms_during_vlm: list[float] = []
        self.latest_tracks: list = []
        self.recent_events: deque = deque(maxlen=15)
        self.prompts: deque = deque(maxlen=10)
        self.last_description: dict | None = None   # latest scene description (any analysis)
        self.last_decision: dict | None = None      # latest typed answers (event analyses, or periodic with OpenJev)
        self.frames_seen = 0
        self.analyses = 0
        self.finished = False
        self.source_name = getattr(self.camera, "name", "?")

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
                self._last_frame = frame
                fast = self.detector_idle is not None and not self._busy
                cap = self.det_max_fps_idle if fast else self.det_max_fps
                due = frame.index % self.every_n == 0 and (cap <= 0 or mono() - self._last_det >= 1.0 / cap)
                if due:
                    self._last_det = mono()
                    res = (self.detector_idle if fast else self.detector).detect(frame.image)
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
                        if self.events.moving_down(tracks, frame.t):
                            self._motion_t = frame.t
                            if self._busy and self._current_type == "periodic":
                                self._preempt.set()
                    for ev in evs:
                        self._on_event(ev)
                    self.incidents.tick(frame.t)
                self.buffer.offer(frame, self.latest_tracks)
                self._pin_ready_jobs()
                with self._cv:
                    self._cv.notify_all()
                if mono() - self._last_stream >= self.stream_period:
                    self._last_stream = mono()
                    self._publish_frame(frame)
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
            self.finished = True
            self.close()
        return self.summary()

    def stop(self) -> None:
        self._stop.set()

    def _on_event(self, ev: Event) -> None:
        self.logs["events"].write(ev.to_dict())
        self.recent_events.append({"type": ev.type, "t": round(ev.t, 2), "wall": ev.wall, "track_id": ev.track_id,
                                   "text": event_text(ev)})
        if ev.type == "descent":
            self._last_descent = ev
        self.incidents.on_event(ev)
        if self.semantic and ev.type in self.semantic_types:
            self.submit(ev)

    def submit(self, ev: Event, future: Future | None = None) -> None:
        key = (ev.type, ev.track_id)
        ahead = max([0.0] + [o for o in self.offsets if o > 0]) if ev.type not in ("query", "periodic") else 0.0
        with self._cv:
            if future is None and key in self._pending:
                return
            if future is None and ev.type == "periodic" and (
                    self._busy or self._jobs or self.now_t - self._motion_t < self.motion_quiet_s):
                return  # periodic checks never queue up behind other work, nor start while someone moves down
            if self._busy and self._current_type == "periodic" and ev.priority > PRIORITY["periodic"]:
                self._preempt.set()  # ... and yield to anything more urgent while they run
            self._pending.add(key)
            heapq.heappush(self._jobs, (ev.t + ahead, -ev.priority, next(self._seq), ev, future))
            if ahead == 0.0:
                self._pinned[id(ev)] = self.buffer.at_offsets(ev.t, self._offsets_for(ev))
            self._cv.notify_all()

    def _offsets_for(self, ev: Event) -> list[float]:
        if ev.type == "query":
            return list(ev.details.get("offsets", [-2.0, 0.0]))
        if ev.type == "periodic":  # a scene check never waits for future frames
            return self.periodic_offsets
        return self.offsets

    def _motion_for(self, ev: Event) -> dict | None:
        """The descent's measurements (with its time, t_event) that this event's decision may use."""
        if ev.type == "descent":
            return {**ev.details, "t_event": ev.t}
        d = self._last_descent
        if d is None or ev.t < d.t:
            return None
        if self.incidents.current is not None or ev.t - d.t <= self.motion_max_age_s:
            return {**d.details, "t_event": d.t}
        return None

    def _pin_ready_jobs(self) -> None:
        with self._cv:
            for ready_t, _, _, ev, _ in self._jobs:
                if id(ev) not in self._pinned and ready_t <= self.now_t:
                    self._pinned[id(ev)] = self.buffer.at_offsets(ev.t, self._offsets_for(ev))

    # ------------------------------------------------------------ worker

    def _next_job(self):
        with self._cv:
            while not self._stop.is_set():
                if self._jobs and (self._draining or self._jobs[0][0] <= self.now_t):
                    job = heapq.heappop(self._jobs)
                    self._pending.discard((job[3].type, job[3].track_id))
                    self._busy, self._busy_since = True, time.time()
                    self._current_type = job[3].type
                    self._preempt.clear()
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
                    self._busy, self._busy_since, self._current_type = False, None, None
                    self._cv.notify_all()

    def _run_job(self, ev: Event) -> dict:
        cur = self.incidents.current
        # a recheck whose incident closed while it waited has nothing left to check; a low posture adds
        # nothing to an incident already confirmed (only getting up, or a recheck, moves it on), and on
        # a slow machine skipping it lets the get-up check run sooner
        if (ev.type == "recheck" and (cur is None or cur.id != ev.details.get("incident", cur.id))) or \
                (ev.type == "low_posture" and cur is not None and cur.status in ("confirmed", "escalated")):
            with self._cv:
                self._pinned.pop(id(ev), None)
            return {}
        with self._cv:
            frames = self._pinned.pop(id(ev), None)
        if frames is None:
            frames = self.buffer.at_offsets(ev.t, self._offsets_for(ev))
        if ev.type == "query":
            if ev.details.get("decide"):
                result = self.semantic.analyze(ev, frames, motion=self._motion_for(ev))
            else:
                return self.semantic.ask(ev.details["question"], frames, ev.t)
        else:
            if not frames:
                return {}
            decide, stop = True, None
            if ev.type == "periodic":
                pd = self.periodic_decisions
                decide = pd is True or (pd == "auto" and self.semantic.openjev_available())
                stop = self._preempt.is_set
            result = self.semantic.analyze(ev, frames, should_stop=stop, decide=decide, motion=self._motion_for(ev))
        result["t_done"] = self.now_t
        result["event_to_decision_s"] = self.now_t - ev.t
        if result.get("preempted"):
            self.logs["analyses"].write({**result, "note": "preempted by a more urgent event"})
            return result
        self.analyses += 1
        self.logs["analyses"].write(result)
        if result.get("description") or (result.get("vlm") or {}).get("error"):
            self.last_description = _description(result, self.now_t)
        if result.get("summary"):
            self.last_decision = _decision(result, self.now_t)
        inc = self.incidents.on_decision(ev, result.get("summary") or {}, self.now_t) if result.get("summary") else None
        if inc is not None and inc.open and not self._draining and self.recheck_every_s > 0:
            aspect = self.latest_tracks[0].aspect if self.latest_tracks else None
            self.submit(Event("recheck", self.now_t + self.recheck_every_s, ev.track_id,
                              {"since_open_s": self.now_t + self.recheck_every_s - inc.opened_t, "aspect": aspect,
                               "incident": inc.id}))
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
        # a real-time source keeps its clock running after the last frame, so decisions that finish
        # later are timed as they would be on a live camera (not all at the clip's last frame)
        t_last, live_clock = self.now_t, bool(getattr(self.camera, "realtime", True))
        with self._cv:
            self._draining = True
            self._cv.notify_all()
        while time.time() - t0 < timeout_s:
            if live_clock:
                self.now_t = t_last + (time.time() - t0)
            with self._cv:
                if not self._jobs and not self._busy:
                    break
            time.sleep(0.1)
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        self._worker.join(timeout=5)

    # ------------------------------------------------------------ outputs

    def _voice_text(self, inc) -> str | None:
        if not self.voice_cfg.get("enabled", True):
            return None
        key = "recovered" if inc.status == "resolved" and inc.resolution == "recovered" else inc.status
        tmpl = self.voice_cfg.get(key, VOICE.get(key))
        if not tmpl:
            return None
        name = (self.voice_cfg.get("name") or "").strip()
        text = tmpl.replace("{name}", f"{name}, " if name else "").strip()
        return text[:1].upper() + text[1:]

    def _incident_changed(self, inc, why: str) -> None:
        rec = {"t": self.now_t, "why": why, **inc.to_dict()}
        prompt = self._voice_text(inc)
        if prompt:
            rec["prompt"] = prompt
            self.prompts.append({"text": prompt, "t": round(self.now_t, 2), "wall": time.time(), "status": inc.status,
                                 "incident": inc.id})
        self.logs["incidents"].write(rec)
        msg = f"Incident {inc.id} {inc.status}{' (' + inc.resolution + ')' if inc.resolution else ''}: {why}"
        print(f"[edgewatch] {msg}" + (f' | "{prompt}"' if prompt else ""), flush=True)
        url, cmd = self.notify_cfg.get("webhook_url"), self.notify_cfg.get("command")
        if url:
            threading.Thread(target=_post_quietly, args=(url, rec), daemon=True).start()
        if cmd:
            threading.Thread(target=_run_quietly, args=(cmd.replace("{message}", prompt or msg),), daemon=True).start()
        if self._draining and self._last_frame is not None:  # no new frames will redraw the banner
            try:
                self._publish_frame(self._last_frame)
            except Exception:
                pass

    def _publish_frame(self, frame) -> None:
        import cv2

        img = resize_max_side(frame.image, self.stream_max_side).copy()
        s = img.shape[1] / frame.image.shape[1]
        inc = self.incidents.current
        trig = inc.trigger.track_id if inc else None
        for tr in self.latest_tracks:
            st = self.events.state(tr.id)
            low = st is not None and st.low_since is not None
            if inc and tr.id == trig and inc.status != "suspected":
                color = (40, 40, 230)
            elif low or (inc and tr.id == trig):
                color = (0, 165, 255)
            else:
                color = (90, 210, 90)
            x1, y1, x2, y2 = (int(v * s) for v in tr.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            _text(img, f"#{tr.id} {tr.score:.2f}", (x1, max(14, y1 - 4)), 0.45, color)
        for tr in self.tracker.missing():
            x1, y1, x2, y2 = (int(v * s) for v in tr.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)
            _text(img, f"#{tr.id} lost", (x1, max(14, y1 - 4)), 0.4, (170, 170, 170))
        _text(img, f"t {frame.t:5.1f}s  {self.fps.rate():4.1f} fps  det {self._det_p50():.0f} ms", (8, 18), 0.48,
              (255, 255, 255), bg=True)
        if inc:
            label = f"INCIDENT {inc.id}: {inc.status.upper()}"
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(img, (img.shape[1] - tw - 16, 4), (img.shape[1] - 4, 28), (40, 40, 200), -1)
            cv2.putText(img, label, (img.shape[1] - tw - 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        if self.prompts and time.time() - self.prompts[-1]["wall"] < 8:
            _caption(img, self.prompts[-1]["text"])
        jpeg = encode_jpeg(img, 80)
        with self._frame_cv:
            self._frame_jpeg = jpeg
            self._frame_seq += 1
            self._frame_cv.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._frame_cv:
            if self._frame_seq <= last_seq:
                self._frame_cv.wait(timeout)
            return (self._frame_jpeg, self._frame_seq) if self._frame_seq > last_seq else (None, last_seq)

    def _det_p50(self) -> float:
        v = summarize((self.det_ms_during_vlm if self._busy else self.det_ms)[-60:])["p50"]
        return 0.0 if v != v else v

    def _log_perf(self, t: float) -> None:
        det = summarize(self.det_ms[-300:])
        self.logs["perf"].write({"t": t, "fps": round(self.fps.rate(), 2), "det_ms_p50": det["p50"], "det_ms_p95": det["p95"],
                                 "tracks": len(self.latest_tracks), "buffer": len(self.buffer), "jobs": len(self._jobs),
                                 "vlm_busy": self._busy, "cpu_temp_c": cpu_temp_c()})

    def state(self) -> dict:
        """Everything the dashboard shows, without network I/O (called several times a second)."""
        inc = self.incidents.current or (self.incidents.incidents[-1] if self.incidents.incidents else None)
        sem = self.semantic
        src = None
        if sem is not None:
            src = sem.decider_kind if sem._jev_ok else ("vlm-direct" if sem.fallback == "vlm_direct" and sem.handle else "none")
        return {"now_wall": time.time(), "t": round(self.now_t, 2), "source": self.source_name, "finished": self.finished,
                "frames": self.frames_seen, "dropped": getattr(self.camera, "dropped", 0), "buffered": len(self.buffer),
                "fps": round(self.fps.rate(), 1),
                "det_ms": round(self._det_p50(), 1), "detector": f"{self.detector.name}:{getattr(self.detector, 'model_name', '')}",
                "vlm": sem.vlm_name if sem else None, "vlm_busy": self._busy, "busy_since": self._busy_since,
                "jobs": len(self._jobs), "decision_source": src, "current_job": self._current_type,
                "decider": sem.decider_name if sem else None,
                "tracks": [tr.to_dict() for tr in self.latest_tracks], "analysis": self.last_description,
                "decision": self.last_decision,
                "incident": inc.to_dict() if inc else None, "events": list(self.recent_events),
                "prompts": list(self.prompts), "analyses": self.analyses, "questions": self.question_meta,
                "open_threshold": self.open_threshold}

    def status(self) -> dict:
        inc = self.incidents.current
        return {"t": self.now_t, "fps": round(self.fps.rate(), 2), "frames": self.frames_seen,
                "tracks": [tr.to_dict() for tr in self.latest_tracks], "jobs_pending": len(self._jobs),
                "vlm_busy": self._busy, "analyses": self.analyses, "incident": inc.to_dict() if inc else None,
                "detector": getattr(self.detector, "name", "?"), "vlm": self.semantic.vlm_name if self.semantic else None}

    def summary(self) -> dict:
        return {"run_dir": str(self.run_dir), "frames": self.frames_seen, "analyses": self.analyses,
                "dropped_frames": getattr(self.camera, "dropped", 0),
                "detector_ms": summarize(self.det_ms), "detector_ms_during_vlm": summarize(self.det_ms_during_vlm),
                "incidents": [i.to_dict() for i in self.incidents.incidents]}

    def _show(self, frame) -> bool:
        import cv2

        with self._frame_cv:
            jpeg = self._frame_jpeg
        if jpeg:
            from .util import decode_jpeg

            cv2.imshow("edgewatch", decode_jpeg(jpeg))
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    def close(self) -> None:
        for closer in (getattr(self.camera, "close", None), getattr(self.detector, "close", None),
                       getattr(self.detector_idle, "close", None), getattr(self.semantic, "close", None)):
            try:
                if closer:
                    closer()
            except Exception:
                pass
        for w in self.logs.values():
            w.close()


def event_text(ev: Event) -> str:
    d = ev.details or {}
    if ev.type == "descent":
        lost = " (lost by the detector)" if d.get("lost_during_descent") else ""
        return f"went down in {d.get('duration_s', 0):.2f}s, drop {d.get('drop_frac', 0):.0%}{lost}"
    if ev.type in ("low_posture", "long_lie"):
        return f"low for {d.get('low_for_s', 0):.0f}s"
    if ev.type == "rose_up":
        return f"back up after {d.get('low_for_s', 0):.0f}s"
    if ev.type == "camera_moved":
        return f"camera moved {d.get('shift_px', 0):.0f}px"
    if ev.type == "recheck":
        return f"recheck {d.get('since_open_s', 0):.0f}s after the incident opened"
    return ev.type.replace("_", " ")


def _description(result: dict, now_t: float) -> dict:
    vlm = result.get("vlm") or {}
    ev = result.get("event") or {}
    return {"event": ev.get("type"), "t_event": ev.get("t"), "t_done": now_t, "wall_done": time.time(),
            "description": result.get("description") or vlm.get("text"), "vlm_model": vlm.get("model"),
            "vlm_error": vlm.get("error"), "frames_t": result.get("frames_t"), "vlm_ms": vlm.get("total_ms"),
            "ttft_ms": vlm.get("ttft_ms"), "tok_s": vlm.get("gen_tok_s"),
            "image_tokens": (vlm.get("stages") or {}).get("image_tokens"),
            "vision_ms": (vlm.get("stages") or {}).get("vision_ms")}


def _decision(result: dict, now_t: float) -> dict:
    dec = result.get("decision") or {}
    ev = result.get("event") or {}
    return {"event": ev.get("type"), "t_event": ev.get("t"), "t_done": now_t, "wall_done": time.time(),
            "source": result.get("decision_source"), "model": dec.get("model"),
            "latency_ms": (result.get("timings_ms") or {}).get("openjev"), "answers": dec.get("answers"),
            "summary": result.get("summary"), "jev_error": result.get("jev_error"), "motion": result.get("motion")}


def _text(img, text, org, scale, color, bg=False) -> None:
    import cv2

    if bg:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (org[0] - 4, org[1] - th - 6), (org[0] + tw + 4, org[1] + 6), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _caption(img, text: str) -> None:
    """Burned-in caption like the demo's voice-prompt subtitles: white, outlined, near the bottom."""
    import cv2

    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 42:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    scale = max(0.6, img.shape[1] / 900)
    y = img.shape[0] - 18 - (len(lines) - 1) * int(34 * scale)
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        x = (img.shape[1] - tw) // 2
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(34 * scale)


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
