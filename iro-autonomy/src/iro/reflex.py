"""Reflexes: what IRO does by itself within a fraction of a second, without asking the model.

  track     keep the closest face in the middle of the picture: the eyes look toward a face slightly
            off-centre (fast, firmware LOOK lasts 3 s), the head turns in short ramped steps toward
            a face far off-centre. The camera is in the head, so each step moves the picture: the
            camera closes the loop (architecture doc, phase 2). Face lost for a while: head back.
  mirror    when the closest face settles on an emotion (edgewatch holds it 0.8 s first), play the
            matching scene: happy -> happy, sad / fear / angry -> comfort, surprise -> ooh, ...
            (reflex.scenes). Strength 1-3 follows the model's confidence.
  greet     a face arrives: a small hello, at most once per greet_cooldown_s.
            While the decider runs (decider.py), greetings and mirroring are left to it: Laya picks
            the scene. Both come back by themselves if Laya stops.
  hear      a sentence is heard: the feeling scene from ~/pi's emotion_bank, like companion.py, or
            an "I heard you" ack. Asleep, only a wake phrase does anything: it wakes IRO.
  check-in  edgewatch's check-in (10 s of a negative emotion) goes to the agent; if the agent cannot
            be reached, the reflex comforts instead.
  voice     a voice from the side (sound_direction, both head mics) while nobody is in view: the eyes
            look and the head turns toward it, so the camera can find the face and tracking takes
            over (architecture doc, phase 3).

Every action goes through Body.request("reflex", ...), so teleop, the agent's lease and sleep win.
"""
from __future__ import annotations

import time

from .catalog import SCENES


class Reflex:
    def __init__(self, body, cfg: dict, bridge=None, clock=time.monotonic):
        self.body = body
        self.bridge = bridge
        self.clock = clock
        t, r, s = cfg["tracking"], cfg["reflex"], cfg["speech"]
        self.deadband = float(t["deadband"])
        self.eyes_band = float(t["eyes_band"])
        self.step_gain_ms = float(t["step_gain_ms"])
        self.step_ms_min = int(t["step_ms_min"])
        self.step_ms_max = int(t["step_ms_max"])
        self.min_step_interval_s = float(t["min_step_interval_s"])
        self.look_refresh_s = float(t["look_refresh_s"])
        self.lost_recenter_s = float(t["lost_recenter_s"])
        self.scene_map = {k: v for k, v in (r.get("scenes") or {}).items() if v}
        bad = [v for v in self.scene_map.values() if v not in SCENES]
        if bad:
            raise ValueError(f"reflex.scenes names unknown scenes: {', '.join(bad)}")
        self.greet = bool(r["greet"])
        self.min_confidence = float(r["min_confidence"])
        self.scene_gap_s = float(r["scene_gap_s"])
        self.same_emotion_cooldown_s = float(r["same_emotion_cooldown_s"])
        self.greet_cooldown_s = float(r["greet_cooldown_s"])
        self.checkin_fallback = bool(r["checkin_fallback"])
        v = cfg["sound_direction"]
        self.voice_min_deg = float(v["turn_min_deg"])
        self.head_deg_per_s = float(v["head_deg_per_s"])
        self.max_turn_ms = int(v["max_turn_ms"])
        self.voice_only_without_face = bool(v["only_without_face"])
        self.voice_cooldown_s = float(v["turn_cooldown_s"])
        self.last_voice_turn_t = -1e9
        self.ack = bool(s["ack"])
        self.wake_phrases = [p.lower() for p in s.get("wake_phrases") or []]
        self.last_face_t = -1e9
        self.last_step_t = -1e9
        self.last_look_t = -1e9
        self.last_scene_t = -1e9
        self.last_greet_t = -1e9
        self.last_emotion: str | None = None
        self.last_emotion_t = -1e9
        self.last_action: dict | None = None
        self.scenes_taken = lambda: False  # the service points this at Decider.takes_reflex_scenes

    # ------------------------------------------------------------ perception
    def on_perception(self, perception, new_events: list[dict]) -> None:
        now = self.clock()
        primary = perception.primary()
        self.track(primary, now)
        for ev in new_events:
            self.on_event(ev, primary, now)

    def _act(self, action: str, args: dict | None, now: float, why: str) -> bool:
        res = self.body.request("reflex", action, args or {})
        if res["ok"]:
            self.last_action = {"action": action, **(args or {}), "why": why, "t": now}
        return res["ok"]

    def track(self, face: dict | None, now: float) -> None:
        if not self.body.track or self.body.asleep:
            return
        if face is None:
            if now - self.last_face_t > self.lost_recenter_s:
                if self.body.head_offset_ms:
                    self._act("recenter", None, now, "face lost")
                if self.body.eyes_dir != "center":
                    self._act("look", {"direction": "center"}, now, "face lost")
            return
        self.last_face_t = now
        x = float(face["x"])
        ax = abs(x)
        side = "right" if x > 0 else "left"
        if ax < self.deadband:
            if self.body.eyes_dir != "center" and now - self.last_look_t > 0.5:
                if self._act("look", {"direction": "center"}, now, "face centred"):
                    self.last_look_t = now
            return
        if self.body.eyes_dir != side or now - self.last_look_t > self.look_refresh_s:
            if self._act("look", {"direction": side}, now, f"face {side}"):
                self.last_look_t = now
        if ax >= self.eyes_band and now - self.last_step_t >= self.min_step_interval_s:
            ms = int(min(self.step_ms_max, max(self.step_ms_min, self.step_gain_ms * ax)))
            if self._act("head_step", {"direction": 1 if x > 0 else -1, "ms": ms}, now, f"face far {side}"):
                self.last_step_t = now

    def _scene(self, name: str, level: int, now: float, why: str) -> bool:
        if now - self.last_scene_t < self.scene_gap_s:
            return False
        if self._act("scene", {"name": name, "level": level}, now, why):
            self.last_scene_t = now
            return True
        return False

    def on_event(self, ev: dict, primary: dict | None, now: float) -> None:
        kind, d = ev.get("type"), ev.get("details") or {}
        if kind in ("emotion_change", "face_entered") and self.scenes_taken():
            return
        if kind == "emotion_change":
            if not self.body.mirror or primary is None or ev.get("face") != primary["id"]:
                return
            emotion, conf = d.get("to"), float(d.get("confidence") or 0.0)
            scene = self.scene_map.get(emotion)
            if not scene or conf < self.min_confidence:
                return
            if emotion == self.last_emotion and now - self.last_emotion_t < self.same_emotion_cooldown_s:
                return
            level = 3 if conf >= 0.85 else 2 if conf >= 0.65 else 1
            if self._scene(scene, level, now, f"face #{ev.get('face')} looks {emotion} ({conf:.0%})"):
                self.last_emotion, self.last_emotion_t = emotion, now
        elif kind == "face_entered":
            if self.greet and not self.body.asleep and now - self.last_greet_t >= self.greet_cooldown_s:
                if self._scene("hello", 1, now, f"face #{ev.get('face')} arrived"):
                    self.last_greet_t = now
        elif kind == "checkin":
            if self.checkin_fallback and (self.bridge is None or not self.bridge.healthy()):
                self._scene("comfort", 2, now, "check-in while the agent is unreachable")

    # ------------------------------------------------------------ where a voice comes from
    def on_voice(self, angle_deg: float, face_in_view: bool) -> str | None:
        """A voice from angle_deg (- IRO's left, + its right, relative to the head). Returns what was
        done ("turned left 40 deg") or None."""
        now = self.clock()
        if not self.body.track or self.body.asleep:
            return None
        if face_in_view and self.voice_only_without_face:
            return None
        if abs(angle_deg) < self.voice_min_deg or now - self.last_voice_turn_t < self.voice_cooldown_s:
            return None
        side = "right" if angle_deg > 0 else "left"
        ms = int(min(self.max_turn_ms, abs(angle_deg) / self.head_deg_per_s * 1000))
        self._act("look", {"direction": side}, now, f"voice from the {side}")
        if not self._act("head_step", {"direction": 1 if angle_deg > 0 else -1, "ms": ms}, now,
                         f"voice from the {side} ({angle_deg:+.0f} deg)"):
            return None
        self.last_voice_turn_t = self.last_step_t = self.last_look_t = now
        self.last_face_t = now  # give the camera lost_recenter_s to find the face before turning back
        return f"turned {side} {abs(angle_deg):.0f} deg"

    # ------------------------------------------------------------ speech
    def on_speech(self, text: str, reading: dict | None) -> str | None:
        """React to a heard sentence. Returns the scene played, if any."""
        now = self.clock()
        low = text.lower()
        if self.body.asleep:
            if any(p in low for p in self.wake_phrases):
                if self._act("wake", None, now, f"heard {text!r}"):
                    self.last_scene_t = now
                    return "wake"
            return None
        if not self.ack:
            return None
        scene = (reading or {}).get("scene")
        level = (reading or {}).get("level") or 2
        if scene not in SCENES:
            scene, level = "ack", 1
        res = self.body.request("reflex", "scene", {"name": scene, "level": int(level)})
        if res["ok"]:
            self.last_scene_t = now
            self.last_action = {"action": "scene", "name": scene, "level": level, "why": f"heard {text!r}", "t": now}
            return scene
        return None

    def state(self) -> dict:
        now = self.clock()
        a = dict(self.last_action) if self.last_action else None
        if a:
            a["ago_s"] = round(now - a.pop("t"), 1)
        return {"last": a, "mirror_map": self.scene_map}
