"""The decider: Laya picks which of IRO's scenes to play, from a short menu per situation.

Laya (convaiinnovations/laya, run by edgewatch's ONNX code in laya_worker.py) answers a typed
"choice" question in one forward pass: no text generation, about 0.8 s on the laptop it was measured
on. Zero-shot it is a poor 25-way chooser (probe of 2026-11-08: it matched the emotion word to the
scene of the same name, and the 11+-option temperature makes every answer read 100% confident), so:

  situations  what IRO is looking at: someone arrived, a face holding an emotion (one situation per
              emotion), someone watching quietly, someone left after a visit, nobody for a long time
  menus       each situation offers 3-5 of page 8's scenes plus "nothing" (decider.menus); together
              they reach every expressive scene. sleep / wake (held states the body manages), ack,
              tired_mind (companion's) and answer (IRO does not talk) are never offered.
  gate        Laya's top probability below min_probability: Laya is unsure, and IRO plays what the
              reflex table would (sad -> comfort, an arrival -> hello; decider.unsure = "table"), or
              nothing (unsure = "nothing"). If Laya fails, the table answers too. On the first real
              clip (2026-11-08) Laya was sure of the arrivals (happy, 55-69%) and unsure of a sad face
              (comfort 37%, the rest about 21% each).
  never       scenes never played at a face showing an emotion (decider.never), e.g. no annoyed or
              huff at a sad or angry person, whatever the menu says
  stale       the answer arrives a second or more later: it is dropped if that face is gone or its
              emotion changed, or the answer is older than max_age_s
  log         every decision, and every scene the operator picks in teleop, with the situation text
              (decider.log): the data to score the emotion models and later fine-tune Laya on the
              operator's choices

The scene goes through Body.request("decider", ...): teleop, the agent and sleep win over it, and its
scene keeps the reflexes off IRO's expression while it plays. When the decider runs, the reflexes keep
tracking, voice turns, speech acks and the check-in fallback, and leave greetings and mirroring to it
(decider.replace_reflex_scenes). If Laya cannot start, the reflex table does them as before.
"""
from __future__ import annotations

import json
import math
import queue
import subprocess
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .catalog import SCENES

NOTHING = "nothing"
NEVER_OFFERED = frozenset({"sleep", "wake", "ack", "tired_mind", "answer"})


class LayaError(RuntimeError):
    pass


def edgewatch_dir(d: dict) -> Path:
    """decider.edgewatch_dir, absolute. config.load() and Service anchor it where iro was started; the
    Laya worker and edgewatch then run in it, so nothing relative is handed to them."""
    return config.absolute(d["edgewatch_dir"])


def edgewatch_python(d: dict) -> Path:
    """decider.python (a bare name is found on PATH, a relative path is under edgewatch_dir), else
    edgewatch's venv: .venv/bin/python (Pi), .venv/Scripts/python.exe (Windows)."""
    if d.get("python"):
        return config.interpreter(d["python"], edgewatch_dir(d))
    venv = edgewatch_dir(d) / ".venv"
    return venv / "Scripts" / "python.exe" if (venv / "Scripts").is_dir() else venv / "bin" / "python"


# ------------------------------------------------------------------ Laya in edgewatch's venv

class LayaProcess:
    """laya_worker.py in a child process: load once, then one question at a time."""

    def __init__(self, cfg: dict):
        d = cfg["decider"]
        ew = edgewatch_dir(d)
        self.python = str(edgewatch_python(d))
        self.model_dir = str(config.absolute(d.get("model_dir") or Path("models") / "laya" / "en", base=ew))
        self.cwd = str(ew)
        self.precision = str(d["precision"])
        self.threads = int(d["threads"])
        self.load_timeout_s = float(d["load_timeout_s"])
        self.timeout_s = float(d["decide_timeout_s"])
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.model: str | None = None
        self.error: str | None = None
        self._id = 0
        self._lock = threading.Lock()

    def command(self) -> list[str]:
        return [self.python, str(Path(__file__).with_name("laya_worker.py")), "--model-dir", self.model_dir,
                "--precision", self.precision, "--threads", str(self.threads), "--edgewatch-dir", self.cwd]

    def start(self) -> bool:
        try:
            self.proc = subprocess.Popen(self.command(), cwd=self.cwd if Path(self.cwd).is_dir() else None,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, encoding="utf-8", bufsize=1)
        except OSError as e:
            self.error = f"cannot start {self.python}: {e}"
            return False
        threading.Thread(target=self._read, name="laya-reader", daemon=True).start()
        try:
            first = self.lines.get(timeout=self.load_timeout_s)
        except queue.Empty:
            self.error = f"Laya did not load within {self.load_timeout_s:.0f} s"
            self.close()
            return False
        if not first or not first.get("ready"):
            self.error = (first or {}).get("error") or "Laya worker exited"
            self.close()
            return False
        self.model, self.error = first.get("model"), None
        return True

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self.lines.put(json.loads(line))
            except ValueError:
                pass
        self.lines.put(None)  # the worker exited

    def healthy(self) -> bool:
        return self.proc is not None and self.proc.poll() is None and self.error is None

    def choose(self, state: str, question: dict) -> tuple[dict, float]:
        """(answer, ms) for one choice question."""
        with self._lock:
            if not self.healthy():
                raise LayaError(self.error or "Laya is not running")
            self._id += 1
            try:
                self.proc.stdin.write(json.dumps({"id": self._id, "state": state, "question": question}) + "\n")
                self.proc.stdin.flush()
            except OSError as e:
                self.error = f"Laya worker gone: {e}"
                raise LayaError(self.error) from None
            end = time.monotonic() + self.timeout_s
            while True:
                try:
                    msg = self.lines.get(timeout=max(0.01, end - time.monotonic()))
                except queue.Empty:
                    self.error = f"no answer within {self.timeout_s:.0f} s"
                    self.close()
                    raise LayaError(self.error) from None
                if msg is None:
                    self.error = "Laya worker exited"
                    raise LayaError(self.error)
                if msg.get("id") == self._id:
                    if "error" in msg:
                        raise LayaError(msg["error"])
                    return msg["answer"], float(msg.get("ms") or 0.0)

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


# ------------------------------------------------------------------ situations

@dataclass
class Situation:
    kind: str                  # arrived | <emotion> | watching | left | alone
    face: int | None
    emotion: str | None        # the face's dominant emotion when it was read
    level: int
    text: str                  # what Laya reads
    t: float                   # when it was read (service clock)
    details: dict = field(default_factory=dict)


def spectrum(emotions: dict | None, top: int = 3, floor: float = 0.05) -> str:
    """'sad 62%, neutral 21%, fear 9%': the emotion model's whole reading, not just its top word."""
    if not emotions:
        return ""
    items = sorted(emotions.items(), key=lambda kv: -kv[1])[:top]
    return ", ".join(f"{k} {v:.0%}" for k, v in items if v >= floor)


def spread(emotions: dict | None) -> tuple[float, float] | None:
    """(top probability, normalized entropy 0..1) of a face's emotion distribution."""
    if not emotions:
        return None
    p = [max(1e-12, float(v)) for v in emotions.values()]
    s = sum(p)
    p = [v / s for v in p]
    ent = -sum(v * math.log(v) for v in p) / math.log(len(p)) if len(p) > 1 else 0.0
    return max(p), ent


def describe(face: dict, kind: str, visit_s: float | None) -> str:
    where = {"left": "on IRO's left", "right": "on IRO's right"}.get(face.get("side"), "in front of IRO")
    dist = {"close": "close to IRO", "near": "near IRO", "far": "a little way from IRO"}.get(face.get("distance"), "near IRO")
    bits = [f"A person is {dist}, {where}."]
    if kind == "arrived":
        bits.append("They just came into view.")
    elif visit_s is not None:
        bits.append(f"They have been with IRO for {visit_s:.0f} seconds.")
    emo, held = face.get("emotion"), face.get("for_s")
    if emo:
        word = {"neutral": "calm", "surprise": "surprised", "angry": "angry", "fear": "scared",
                "disgust": "disgusted", "happy": "happy", "sad": "sad", "contempt": "scornful"}.get(emo, emo)
        bits.append(f"Their face looks {word}" + (f" for {held:.0f} seconds." if held else "."))
    sp = spectrum(face.get("emotions"))
    if sp:
        bits.append(f"Emotion scores: {sp}.")
    return " ".join(bits)


# ------------------------------------------------------------------ the decider

class Decider:
    def __init__(self, body, cfg: dict, laya=None, clock=time.monotonic, wall=time.time, background: bool = True):
        d = cfg["decider"]
        self.body = body
        self.cfg = cfg
        self.clock = clock
        self.wall = wall
        self.enabled = bool(d["enabled"])
        self.replace_reflex_scenes = bool(d["replace_reflex_scenes"])
        self.instructions = str(d["instructions"])
        self.min_probability = float(d["min_probability"])
        self.unsure = str(d["unsure"])
        if self.unsure not in ("table", "nothing"):
            raise ValueError('decider.unsure must be "table" or "nothing"')
        self.table = {k: v for k, v in (cfg["reflex"].get("scenes") or {}).items() if v}
        self.table_greets = bool(cfg["reflex"]["greet"])
        self.max_age_s = float(d["max_age_s"])
        self.min_gap_s = float(d["min_gap_s"])
        self.emotion_hold_s = float(d["emotion_hold_s"])
        self.emotion_min_confidence = float(d["emotion_min_confidence"])
        self.watching_after_s = float(d["watching_after_s"])
        self.alone_after_s = float(d["alone_after_s"])
        self.engaged_min_s = float(d["engaged_min_s"])
        self.situation_cooldown_s = float(d["situation_cooldown_s"])
        self.menus = {k: [str(s).lower() for s in v] for k, v in (d.get("menus") or {}).items()}
        self.never = {k: set(str(s).lower() for s in v) for k, v in (d.get("never") or {}).items()}
        for kind, menu in self.menus.items():
            bad = [s for s in menu if s != NOTHING and (s not in SCENES or s in NEVER_OFFERED)]
            if bad:
                raise ValueError(f"decider.menus.{kind}: not offerable: {', '.join(bad)} "
                                 f"(page-8 scenes except {', '.join(sorted(NEVER_OFFERED))}, or 'nothing')")
        self.log_path = Path(str(d["log"])).expanduser() if d.get("log") else None
        self.laya = laya if laya is not None else (LayaProcess(cfg) if self.enabled else None)
        self.background = background
        self.started = False
        self.error: str | None = None if self.enabled else "decider.enabled is false"
        # memory
        self.visit_start: dict[int, float] = {}
        self.done: dict[tuple, float] = {}
        self.last_face_t = clock()
        self.alone_done = False
        self.last_decision_t = -1e9
        self.recent: deque = deque(maxlen=20)
        self.counts: Counter = Counter()
        self.latest_faces: list[dict] = []
        self._mail: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._log_lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> bool:
        if not self.enabled or self.laya is None:
            return False
        ok = self.laya.start() if hasattr(self.laya, "start") else True
        self.error = None if ok else f"Laya unavailable: {getattr(self.laya, 'error', '?')}; reflexes pick scenes"
        print(f"[iro] decider: {'Laya ' + str(getattr(self.laya, 'model', '') or '') + ' ready' if ok else self.error}",
              flush=True)
        if ok and self.background:
            threading.Thread(target=self._work, name="decider", daemon=True).start()
        self.started = ok
        return ok

    def healthy(self) -> bool:
        if not self.started:
            return False
        return self.laya.healthy() if hasattr(self.laya, "healthy") else True

    def takes_reflex_scenes(self) -> bool:
        """The reflexes leave greetings and mirroring to the decider while it can decide."""
        return self.replace_reflex_scenes and self.healthy()

    def close(self) -> None:
        self._stop.set()
        if self.laya is not None and hasattr(self.laya, "close"):
            self.laya.close()

    # ------------------------------------------------------------ reading the room
    def on_perception(self, perception, new_events: list[dict]) -> None:
        now = self.clock()
        faces = perception.faces()
        self.latest_faces = faces
        sit = self.read(faces, new_events, now)
        if sit is not None and self.healthy():
            self.submit(sit)

    def read(self, faces: list[dict], events: list[dict], now: float) -> Situation | None:
        """The one situation worth a decision now, or None. Each fires once per face (emotions again
        after situation_cooldown_s), at most one decision per min_gap_s."""
        left = None
        for ev in events:
            if ev.get("type") == "face_left":
                seen = float((ev.get("details") or {}).get("seen_s") or 0.0)
                start = self.visit_start.pop(ev.get("face"), None)
                visit = max(seen, now - start if start is not None else 0.0)
                if visit >= self.engaged_min_s:
                    left = (ev.get("face"), visit)
        for f in faces:
            self.visit_start.setdefault(f["id"], now)
        if faces:
            self.last_face_t, self.alone_done = now, False
        if now - self.last_decision_t < self.min_gap_s:
            return None
        if not faces:
            if left is not None:
                fid, visit = left
                return self._new("left", fid, None, 1, f"The person who was with IRO for {visit:.0f} seconds "
                                 "has just walked away. Nobody else is in view.", now, {"visit_s": round(visit)})
            if not self.alone_done and now - self.last_face_t >= self.alone_after_s:
                self.alone_done = True
                hour = time.localtime(self.wall()).tm_hour
                part = "night" if hour >= 22 or hour < 6 else "evening" if hour >= 18 else "daytime"
                return self._new("alone", None, None, 1, f"Nobody has been in view for "
                                 f"{(now - self.last_face_t) / 60:.0f} minutes. It is {part}.", now, {"hour": hour})
            return None
        f = faces[0]
        fid, emo = f["id"], f.get("emotion")
        visit = now - self.visit_start.get(fid, now)
        conf = float(f.get("confidence") or 0.0)
        held = float(f.get("for_s") or 0.0)
        if self._fresh_key(("arrived", fid), now, once=True):
            return self._new("arrived", fid, emo, 1, describe(f, "arrived", None), now)
        if emo and emo != "neutral" and held >= self.emotion_hold_s and conf >= self.emotion_min_confidence:
            if emo in self.menus and self._fresh_key((emo, fid), now):
                level = 3 if conf >= 0.85 else 2 if conf >= 0.65 else 1
                return self._new(emo, fid, emo, level, describe(f, emo, visit), now, {"confidence": conf})
        if emo == "neutral" and held >= self.watching_after_s and self._fresh_key(("watching", fid), now):
            return self._new("watching", fid, emo, 1, describe(f, "watching", visit), now)
        return None

    def _fresh_key(self, key: tuple, now: float, once: bool = False) -> bool:
        last = self.done.get(key)
        if last is not None and (once or now - last < self.situation_cooldown_s):
            return False
        self.done[key] = now
        return True

    def _new(self, kind, fid, emo, level, text, now, details=None) -> Situation | None:
        if kind not in self.menus:
            return None
        self.last_decision_t = now
        return Situation(kind, fid, emo, level, text, now, details or {})

    # ------------------------------------------------------------ deciding
    def question(self, kind: str) -> dict:
        opts = {}
        for s in self.menus[kind]:
            opts[s] = "do nothing, stay as IRO is" if s == NOTHING else SCENES[s]
        return {"type": "choice", "instructions": self.instructions, "criteria": opts}

    def submit(self, sit: Situation) -> None:
        if not self.background:
            self.decide(sit)
            return
        try:  # one waiting at most: a newer situation replaces an older one
            self._mail.get_nowait()
        except queue.Empty:
            pass
        self._mail.put_nowait(sit)

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                sit = self._mail.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.decide(sit)
            except Exception as e:  # noqa: BLE001 - a bad answer must not stop the decider
                print(f"[iro] decider failed: {type(e).__name__}: {e}", flush=True)

    def ask(self, sit: Situation) -> tuple[dict | None, float, str | None]:
        try:
            answer, ms = self.laya.choose(sit.text, self.question(sit.kind))
            return answer, ms, None
        except LayaError as e:
            return None, 0.0, str(e)

    def decide(self, sit: Situation, answer=None, ms: float | None = None, faces: list[dict] | None = None) -> dict:
        """Ask Laya (unless the answer is given, as in the benchmark), then act on it."""
        error = None
        if answer is None:
            answer, ms, error = self.ask(sit)
        return self.act(sit, answer, ms or 0.0, error, self.latest_faces if faces is None else faces)

    def table_scene(self, sit: Situation) -> str:
        """What the reflex table plays in this situation (reflex.scenes, reflex.greet)."""
        if sit.kind == "arrived":
            return "hello" if self.table_greets else NOTHING
        if sit.kind == sit.emotion:
            return self.table.get(sit.emotion, NOTHING)
        return NOTHING

    def _fallback(self, sit: Situation, why: str) -> tuple[str, str, str, str | None]:
        banned = self.never.get(sit.emotion or "", set())
        scene = self.table_scene(sit) if self.unsure == "table" else NOTHING
        if scene != NOTHING and scene not in banned:
            return scene, "table", why, None
        return NOTHING, "laya", why, why

    def choose(self, sit: Situation, answer: dict | None, error: str | None = None) -> tuple[str, str, str | None, str | None]:
        """(scene or 'nothing', chosen by 'laya' | 'table', a note, why not acting or None)."""
        if answer is None:
            return self._fallback(sit, f"Laya failed: {error}")
        probs = answer.get("probabilities") or {answer.get("choice"): 1.0}
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        if ranked[0][1] < self.min_probability:
            return self._fallback(sit, f"Laya unsure ({ranked[0][0]} {ranked[0][1]:.0%})")
        banned = self.never.get(sit.emotion or "", set())
        for scene, _ in ranked:
            if scene == NOTHING:
                return NOTHING, "laya", None, "chose nothing"
            if scene not in banned:
                note = None if scene == ranked[0][0] else f"{ranked[0][0]} is never played at a {sit.emotion} face"
                return scene, "laya", note, None
        return NOTHING, "laya", None, "every option is banned for this emotion"

    def still_true(self, sit: Situation, faces: list[dict], now: float) -> str | None:
        """Why the situation no longer holds, or None."""
        if now - sit.t > self.max_age_s:
            return f"stale: answer {now - sit.t:.1f} s after the situation"
        if sit.face is None:
            return "stale: someone came into view" if sit.kind == "alone" and faces else None
        face = next((f for f in faces if f["id"] == sit.face), None)
        if face is None:
            return "stale: that face left"
        if sit.kind != "arrived" and face.get("emotion") != sit.emotion:
            return f"stale: the face now looks {face.get('emotion')}"
        return None

    def act(self, sit: Situation, answer: dict | None, ms: float, error: str | None, faces: list[dict]) -> dict:
        now = self.clock()
        rec = {"kind": "decision", "wall": round(self.wall(), 2), "t": round(sit.t, 2), "situation": sit.kind,
               "face": sit.face, "emotion": sit.emotion, "state": sit.text, "menu": self.menus[sit.kind],
               "laya_ms": round(ms, 1), "details": sit.details}
        scene, by, note, stop = self.choose(sit, answer, error)
        rec.update(answer=(answer or {}).get("choice"), confidence=(answer or {}).get("confidence"),
                   probabilities=(answer or {}).get("probabilities"), scene=scene, by=by)
        if error:
            rec["error"] = error
        if stop is None:
            stop = self.still_true(sit, faces, now)
        if stop is None:
            res = self.body.request("decider", "scene", {"name": scene, "level": sit.level})
            why = res.get("result") or res.get("reason")
            rec.update(outcome="played" if res["ok"] else "refused", why=f"{note}; {why}" if note else why)
        else:
            rec.update(outcome="waited" if scene == NOTHING else "dropped", why=stop)
        self.counts[rec["outcome"]] += 1
        rec["ago_t"] = now
        self.recent.append(rec)
        self._log(rec)
        print(f"[iro] decider: {sit.kind} -> {rec.get('scene', '-')} by {rec['by']} ({rec['outcome']}: {rec['why']})",
              flush=True)
        return rec

    # ------------------------------------------------------------ the operator's choices
    def note_operator(self, scene: str, level: int) -> None:
        """A scene key in teleop: what the operator chose, with what IRO saw. Training data for Laya."""
        faces = self.latest_faces
        if faces:
            f = faces[0]
            visit = self.clock() - self.visit_start.get(f["id"], self.clock())
            text = describe(f, "operator", visit)
        else:
            text = f"Nobody is in view (for {self.clock() - self.last_face_t:.0f} seconds)."
        self._log({"kind": "operator", "wall": round(self.wall(), 2), "t": round(self.clock(), 2), "state": text,
                   "scene": scene, "level": level, "faces": faces[:2]})

    def _log(self, rec: dict) -> None:
        if not self.log_path:
            return
        row = {k: v for k, v in rec.items() if k != "ago_t"}
        try:
            with self._log_lock:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, default=str) + "\n")
        except OSError as e:
            print(f"[iro] decider log: {e}", flush=True)

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        now = self.clock()
        recent = []
        for r in list(self.recent)[-5:]:
            recent.append({"situation": r["situation"], "scene": r.get("scene"), "by": r.get("by"), "outcome": r["outcome"],
                           "why": r.get("why"), "confidence": r.get("confidence"), "laya_ms": r["laya_ms"],
                           "ago_s": round(now - r["ago_t"], 1)})
        return {"enabled": self.enabled, "running": self.healthy(), "error": self.error,
                "model": getattr(self.laya, "model", None), "takes_reflex_scenes": self.takes_reflex_scenes(),
                "counts": dict(self.counts), "recent": recent}
