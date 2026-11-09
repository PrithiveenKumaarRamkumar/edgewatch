"""The bridge to the brain: tells the ZeroClaw agent what IRO notices, and hears back.

Out: observations go to ZeroClaw's webhook channel ([channels.webhook.senses]) as
  POST {"sender": "iro-senses", "content": "...", "thread_id": "iro"}
signed with X-Webhook-Signature: sha256=<HMAC-SHA256(secret, body)>, which ZeroClaw requires. Each
message starts an agent turn; the agent acts through the iro MCP tools.
In: ZeroClaw posts the agent's reply text to send_url = the body service's POST /agent/reply.

A local model on a Pi takes seconds per turn, so the bridge never queues turns behind each other.
One message is in flight at a time. What happens meanwhile is merged into one pending message, sent
when the reply arrives, or after reply_timeout_s if the agent stays silent.

What is worth the agent's time (everything else is left to the reflexes):
  speech      every heard sentence of speech_min_words or more (with ~/pi's feeling reading)
  checkin     edgewatch's check-in: a negative emotion for 10 s
  emotion     the closest face has held a non-neutral emotion for emotion_hold_s at
              emotion_min_confidence, once per face and emotion, at most every min_gap_s
  arrival     a face after nobody for arrival_after_s (or the first face since start)
  left        nobody for left_after_s after someone was there for engaged_min_s
  quiet       nobody seen or heard for quiet_after_s while awake (the agent may let IRO sleep)
Nothing is sent while teleop is in control.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque

INSTRUCTION = ("Decide how IRO responds with the iro tools (often one scene, sometimes nothing). "
               "Then reply with one short line saying what you did.")


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def describe_face(f: dict) -> str:
    emo = f.get("emotion")
    feel = f", {emo} {f['confidence']:.0%}" if emo and f.get("confidence") is not None else ""
    return f"face #{f.get('id')} at the {f['side']}, {f['distance']}{feel}"


class Bridge:
    def __init__(self, cfg: dict, secret: str | None, body, clock=time.monotonic, describe=None):
        b = cfg["bridge"]
        self.url = str(b.get("webhook_url") or "")
        self.secret = secret
        self.enabled = bool(b["enabled"]) and bool(secret) and bool(self.url)
        if self.enabled:
            self.disabled_reason = None
        elif not b["enabled"]:
            self.disabled_reason = "bridge.enabled is false"
        elif not secret:
            self.disabled_reason = f"no webhook secret (${b['secret_env']} or {b['secret_file']})"
        else:
            self.disabled_reason = "no bridge.webhook_url"
        self.body = body
        self.clock = clock
        self.describe = describe
        self.sender, self.thread_id = b["sender"], b["thread_id"]
        self.timeout_s = float(b["timeout_s"])
        self.reply_timeout_s = float(b["reply_timeout_s"])
        self.min_gap_s = float(b["min_gap_s"])
        self.emotion_hold_s = float(b["emotion_hold_s"])
        self.emotion_min_confidence = float(b["emotion_min_confidence"])
        self.arrival_after_s = float(b["arrival_after_s"])
        self.left_after_s = float(b["left_after_s"])
        self.engaged_min_s = float(b["engaged_min_s"])
        self.quiet_after_s = float(b["quiet_after_s"])
        self.speech_min_words = int(b["speech_min_words"])
        # delivery
        self._cv = threading.Condition()
        self._pending: dict | None = None
        self._inflight_since: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.sent = self.failed = self.skipped = 0
        self.last_error: str | None = None
        self.last_error_t = float("-inf")
        self.last_ok_t = float("-inf")
        self.outbox: deque = deque(maxlen=5)
        self.replies: deque = deque(maxlen=5)
        # what has been told
        now = clock()
        self.last_emotion_sent_t = float("-inf")
        self.told_emotion: dict = {}
        self.last_face_seen_t: float | None = None
        self.engaged_since: float | None = None
        self.left_told = True
        self.quiet_told = False
        self.last_activity_t = now

    # ------------------------------------------------------------ delivery
    def start(self) -> None:
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="bridge", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()

    def healthy(self) -> bool:
        """Enabled, and the last delivery did not fail."""
        return self.enabled and self.last_ok_t >= self.last_error_t

    def notify(self, kind: str, line: str, priority: int = 1) -> bool:
        if not self.enabled:
            return False
        if self.body.teleop_active():
            self.skipped += 1
            return False
        with self._cv:
            p = self._pending
            if p is None:
                self._pending = {"priority": priority, "kinds": [kind], "lines": [line]}
            else:
                p["priority"] = max(p["priority"], priority)
                p["kinds"].append(kind)
                p["lines"] = (p["lines"] + [line])[-4:]
            self._cv.notify_all()
        return True

    def on_reply(self, content: str, thread_id: str | None = None) -> None:
        now = self.clock()
        with self._cv:
            self._inflight_since = None
            self.replies.append({"t": now, "wall": round(time.time(), 2), "text": content})
            self._cv.notify_all()
        print(f"[agent] {content}", flush=True)

    def _waiting(self) -> bool:
        if self._pending is None:
            return True
        return self._inflight_since is not None and self.clock() - self._inflight_since < self.reply_timeout_s

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cv:
                while not self._stop.is_set() and self._waiting():
                    self._cv.wait(timeout=0.5)
                if self._stop.is_set():
                    return
                msg, self._pending = self._pending, None
                self._inflight_since = self.clock()
            ok = self.send(self.compose(msg["lines"]))
            if not ok:
                with self._cv:
                    self._inflight_since = None

    def compose(self, lines: list[str]) -> str:
        parts = ["[IRO senses]", *lines]
        if self.describe:
            try:
                parts.append(f"Now: {self.describe()}")
            except Exception:
                pass
        parts.append(INSTRUCTION)
        return "\n".join(parts)

    def send(self, content: str) -> bool:
        body = json.dumps({"sender": self.sender, "content": content, "thread_id": self.thread_id}).encode()
        req = urllib.request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", "X-Webhook-Signature": sign(self.secret, body)})
        now = self.clock()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                r.read()
            self.sent += 1
            self.last_ok_t = now
            self.outbox.append({"t": now, "wall": round(time.time(), 2), "text": content})
            return True
        except urllib.error.HTTPError as e:
            why = {401: "ZeroClaw rejected the signature: the webhook secrets differ",
                   503: "ZeroClaw's channel queue is full"}.get(e.code, f"HTTP {e.code}")
            self.last_error = why
        except (urllib.error.URLError, OSError) as e:
            self.last_error = f"ZeroClaw webhook unreachable at {self.url}: {getattr(e, 'reason', e)}"
        self.failed += 1
        self.last_error_t = now
        print(f"[iro] bridge: {self.last_error}", flush=True)
        return False

    # ------------------------------------------------------------ what is worth telling
    def on_perception(self, perception, new_events: list[dict]) -> None:
        now = self.clock()
        faces = perception.faces()
        asleep = self.body.asleep
        for ev in new_events:
            if ev.get("type") == "checkin":
                d = ev.get("details") or {}
                streak = ", then ".join(d.get("streak") or [d.get("emotion", "negative")])
                self.notify("checkin", f"Face #{ev.get('face')} has looked {streak} for {float(d.get('for_s') or 0):.0f} s.", 3)
        if faces:
            first = faces[0]
            if self.last_face_seen_t is None or now - self.last_face_seen_t > self.arrival_after_s:
                self.notify("arrival", f"Someone came into view: {describe_face(first)}."
                            + (" IRO is asleep." if asleep else ""), 2)
            self.last_face_seen_t = now
            self.last_activity_t = now
            if self.engaged_since is None:
                self.engaged_since = now
            self.left_told = self.quiet_told = False
            emo, conf = first.get("emotion"), float(first.get("confidence") or 0.0)
            if emo and self.told_emotion.get(first["id"]) != emo:
                if emo == "neutral":
                    self.told_emotion[first["id"]] = emo
                elif (conf >= self.emotion_min_confidence and float(first.get("for_s") or 0) >= self.emotion_hold_s
                      and now - self.last_emotion_sent_t >= self.min_gap_s):
                    if self.notify("emotion", f"Face #{first['id']} has looked {emo} for {float(first['for_s']):.0f} s "
                                   f"({emo} {conf:.0%}, at the {first['side']}, {first['distance']}).", 1):
                        self.told_emotion[first["id"]] = emo
                        self.last_emotion_sent_t = now
            return
        if self.last_face_seen_t is not None and not self.left_told and now - self.last_face_seen_t >= self.left_after_s:
            self.left_told = True
            stayed = (self.last_face_seen_t - self.engaged_since) if self.engaged_since is not None else 0
            self.engaged_since = None
            if stayed >= self.engaged_min_s:
                self.notify("left", f"The person left after about {stayed / 60:.0f} min.", 1)
        if not asleep and not self.quiet_told and now - self.last_activity_t >= self.quiet_after_s:
            self.quiet_told = True
            self.notify("quiet", f"Nobody seen or heard for {self.quiet_after_s / 60:.0f} min.", 1)

    def on_speech(self, text: str, reading: dict | None, reflex_scene: str | None) -> None:
        self.last_activity_t = self.clock()
        self.quiet_told = False
        if len(text.split()) < self.speech_min_words:
            return
        feeling = ""
        if reading and reading.get("feeling"):
            feeling = f" (feeling: {reading['feeling']}, strength {reading.get('level') or '?'})"
        reflex = f" IRO's reflex already played {reflex_scene}." if reflex_scene else ""
        self.notify("speech", f'Heard someone say: "{text}"{feeling}.{reflex}', 3)

    def state(self) -> dict:
        now = self.clock()
        with self._cv:
            inflight = None if self._inflight_since is None else round(now - self._inflight_since, 1)
            pending = list(self._pending["kinds"]) if self._pending else []
        last_reply = self.replies[-1] if self.replies else None
        return {"enabled": self.enabled, "disabled_reason": self.disabled_reason, "healthy": self.healthy(),
                "url": self.url, "sent": self.sent, "failed": self.failed, "skipped_teleop": self.skipped,
                "last_error": self.last_error, "waiting_for_reply_s": inflight, "pending": pending,
                "last_reply": None if last_reply is None else
                {"text": last_reply["text"], "ago_s": round(now - last_reply["t"], 1)}}
