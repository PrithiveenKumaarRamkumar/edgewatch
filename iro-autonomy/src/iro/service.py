"""The body service: the one process that owns IRO's boards, microphone and speaker.

It runs the reflexes and the decider (Laya picking scenes, when decider.enabled), sends
observations to the agent, and answers a small HTTP API on 127.0.0.1
(control.port, 8770). The MCP server (the agent's hands) and the teleop client (the operator's
keyboard) both use that API, so every command passes the same arbiter (body.py):

  GET  /state            everything IRO knows: control, sleep, scene, faces, speech, agent link
  GET  /summary          the same in a few lines of text (what the agent reads)
  POST /cmd              {"source": "agent"|"teleop"|"reflex", "action": "...", "args": {...}}
  POST /hear             {"text": "..."}: a heard sentence (also how to test without a microphone)
  POST /ask              {"question": "..."}: edgewatch's VLM about the live frame, when configured
  POST /agent/reply      ZeroClaw's webhook send_url: the agent's reply text

The API has no authentication and must stay on 127.0.0.1.
"""
from __future__ import annotations

import json
import signal
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config as config_mod
from .backend import make_backend
from .body import Body
from .bridge import Bridge, describe_face
from .decider import Decider
from .perception import Perception
from .reflex import Reflex


class Service:
    def __init__(self, cfg: dict, backend=None, clock=time.monotonic, laya=None):
        self.cfg = config_mod.anchor_paths(cfg)  # before the pi backend moves into ~/pi
        self.clock = clock
        self.backend = backend if backend is not None else make_backend(cfg)
        self.body = Body(self.backend, cfg, clock)
        self.bridge = Bridge(cfg, config_mod.webhook_secret(cfg), self.body, clock, describe=self.summary_line)
        self.reflex = Reflex(self.body, cfg, self.bridge, clock)
        self.decider = Decider(self.body, cfg, laya=laya, clock=clock)
        self.reflex.scenes_taken = self.decider.takes_reflex_scenes
        self.perception = Perception(cfg, on_update=self._on_perception, clock=clock)
        self.speech_enabled = bool(cfg["speech"]["enabled"])
        self.listening = False
        self.heard: deque = deque(maxlen=10)
        self.ears = None  # where voices come from (doa.Ears), when sound_direction.enabled
        self.ears_error: str | None = None
        self.voices: deque = deque(maxlen=10)
        self.started = clock()
        self.http: ThreadingHTTPServer | None = None

    # ------------------------------------------------------------ inputs
    def _on_perception(self, perception, new_events) -> None:
        for consumer in (self.reflex.on_perception, self.decider.on_perception, self.bridge.on_perception):
            try:
                consumer(perception, new_events)
            except Exception as e:
                print(f"[iro] {consumer.__qualname__} failed: {type(e).__name__}: {e}", flush=True)

    def hear(self, text: str) -> dict:
        """A sentence from the microphone (or POST /hear): reflex first, then the agent."""
        text = (text or "").strip()
        if not text:
            return {"ok": False, "reason": "empty text"}
        reading = self.backend.analyze_text(text)
        played = self.reflex.on_speech(text, reading)
        self.heard.append({"t": self.clock(), "text": text, "reading": reading, "reflex": played})
        self.bridge.on_speech(text, reading, played)
        print(f"[iro] heard {text!r}" + (f" -> {played}" if played else ""), flush=True)
        return {"ok": True, "reading": reading, "reflex": played}

    def on_voice(self, angle: float) -> None:
        """A voice direction from the head microphones: the reflex may turn toward it."""
        did = self.reflex.on_voice(angle, bool(self.perception.faces()))
        self.voices.append({"t": self.clock(), "angle": round(angle, 1), "did": did})
        print(f"[iro] voice from {angle:+.0f} deg" + (f" -> {did}" if did else ""), flush=True)

    def command(self, source: str, action: str, args: dict | None = None) -> dict:
        res = self.body.request(source, action, args or {})
        if source == "teleop" and action == "scene" and res["ok"] and self.body.current:
            self.decider.note_operator(self.body.current["scene"], self.body.current["level"])
        return res

    # ------------------------------------------------------------ what IRO knows
    def world(self) -> dict:
        now = self.clock()
        heard = [{"text": h["text"], "ago_s": round(now - h["t"], 1),
                  "feeling": (h["reading"] or {}).get("feeling"), "reflex": h["reflex"]} for h in self.heard]
        voices = [{"angle": v["angle"], "ago_s": round(now - v["t"], 1), "did": v["did"]} for v in self.voices]
        ears = {"enabled": self.ears is not None, "error": self.ears_error or (self.ears.error if self.ears else None),
                "running": bool(self.ears and self.ears.running), "last_window": self.ears.finder.last_window if self.ears else None}
        return {"body": self.body.state(), "perception": self.perception.summary(), "heard": heard[-5:],
                "voices": voices[-5:], "ears": ears, "listening": self.listening, "reflex": self.reflex.state(), "decider": self.decider.state(),
                "agent": self.bridge.state(),
                "backend": self.backend.status(), "uptime_s": round(now - self.started)}

    def summary_line(self) -> str:
        """One line for the bottom of each message to the agent."""
        b = self.body.state()
        faces = self.perception.faces()
        bits = ["asleep" if b["asleep"] else "awake",
                f"{len(faces)} face{'s' if len(faces) != 1 else ''} in view" if faces else "nobody in view"]
        if b["current"]:
            cur = b["current"]
            what = cur.get("scene") or f"{cur.get('expression')} eyes"
            bits.append(f"last action: {what} by {cur['source']} {cur['ago_s']:.0f} s ago")
        return "; ".join(bits)

    def summary(self) -> str:
        """A few lines of text: what get_world_state returns to the agent."""
        now = self.clock()
        b = self.body.state()
        p = self.perception.summary()
        lines = []
        if b["control"] == "teleop":
            left = "until released" if b["teleop_locked"] else f"for {b['teleop_remaining_s']:.0f} s more"
            lines.append(f"control: TELEOP - an operator is in control {left}; do not act")
        else:
            lines.append("control: autonomous")
        reflexes = f"face tracking {'on' if b['track_face'] else 'off'}, emotion mirroring {'on' if b['mirror_emotions'] else 'off'}"
        lines.append(f"state: {'ASLEEP' if b['asleep'] else 'awake'}; {reflexes}")
        if b["current"]:
            cur = b["current"]
            what = cur.get("scene") or f"{cur.get('expression')} eyes"
            lines.append(f"last action: {what} (level {cur.get('level')}) by {cur['source']}, {cur['ago_s']:.0f} s ago")
        if not p["ok"]:
            lines.append(f"camera: unavailable ({p['error']})")
        elif not p["faces"]:
            lines.append("faces: nobody in view")
        else:
            for f in p["faces"][:3]:
                held = f" for {f['for_s']:.0f} s" if f.get("for_s") is not None else ""
                lines.append(f"face: {describe_face(f)}{held}")
        if self.voices and now - self.voices[-1]["t"] < 30:
            v = self.voices[-1]
            side = "right" if v["angle"] > 0 else "left"
            lines.append(f"voice heard from IRO's {side} ({v['angle']:+.0f} deg) {now - v['t']:.0f} s ago")
        for h in list(self.heard)[-2:]:
            feel = (h["reading"] or {}).get("feeling")
            lines.append(f'heard {now - h["t"]:.0f} s ago: "{h["text"]}"' + (f" (feeling {feel})" if feel else ""))
        dec = self.decider.state()
        if dec["recent"]:
            r = dec["recent"][-1]
            lines.append(f"decider (Laya): {r['situation']} -> {r['scene'] or '-'}, {r['outcome']} {r['ago_s']:.0f} s ago")
        lines.append(f"head turned {b['head_offset_ms']:+d} ms from centre; agent driving "
                     f"{'allowed' if b['agent_can_drive'] else 'off'}")
        return "\n".join(lines)

    # ------------------------------------------------------------ lifecycle
    def start(self, serve: bool = True) -> None:
        if self.decider.enabled:  # loads Laya (a few seconds) before the eyes start reporting
            self.decider.start()
        self.perception.start()
        self.bridge.start()
        if self.speech_enabled:
            self.listening = bool(self.backend.start_listener(self.hear))
        if self.cfg["sound_direction"]["enabled"]:
            try:
                from .doa import Ears
            except ImportError as e:  # numpy missing
                self.ears_error = f"hear-where needs numpy: {e}"
                print(f"[iro] {self.ears_error}", flush=True)
            else:
                self.ears = Ears(self.cfg, self.on_voice, is_muted=self.backend.muted, clock=self.clock)
                self.ears.start()
        if serve:
            c = self.cfg["control"]
            self.http = serve_api(self, c["host"], int(c["port"]))
        print(f"[iro] body service up: backend {self.backend.name}, control "
              f"http://{self.cfg['control']['host']}:{self.cfg['control']['port']}, perception "
              f"{self.perception.url if self.perception.enabled else 'off'}, agent bridge "
              f"{'on' if self.bridge.enabled else 'off (' + str(self.bridge.disabled_reason) + ')'}, "
              f"speech {'on' if self.listening else 'off'}, voice direction {'on' if self.ears else 'off'}, "
              f"decider {'Laya' if self.decider.healthy() else 'off'}", flush=True)

    def close(self) -> None:
        self.perception.close()
        self.decider.close()
        self.bridge.close()
        if self.ears:
            self.ears.close()
        if self.http:
            self.http.shutdown()
        try:
            self.body.shutdown()
        finally:
            self.backend.close()

    def run_forever(self) -> None:
        self.start()
        done = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: done.set())
            except (ValueError, OSError):
                pass
        try:
            while not done.wait(0.5):
                pass
        finally:
            print("[iro] stopping: motors stop, head back", flush=True)
            self.close()


def serve_api(service: Service, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, default=str).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/state":
                return self._json(200, service.world())
            if path == "/summary":
                return self._send(200, service.summary().encode(), "text/plain; charset=utf-8")
            if path == "/health":
                return self._json(200, {"ok": True})
            self._json(404, {"detail": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
            except ValueError as e:
                return self._json(400, {"detail": f"bad JSON: {e}"})
            try:
                if path == "/cmd":
                    return self._json(200, service.command(str(body.get("source", "")), str(body.get("action", "")),
                                                           body.get("args") or {}))
                if path == "/hear":
                    return self._json(200, service.hear(str(body.get("text", ""))))
                if path == "/ask":
                    q = str(body.get("question", "")).strip()
                    if not q:
                        return self._json(400, {"detail": "question is required"})
                    try:
                        return self._json(200, {"ok": True, **service.perception.ask(q)})
                    except Exception as e:
                        return self._json(200, {"ok": False, "reason": f"camera question failed: {e}"})
                if path == "/agent/reply":
                    service.bridge.on_reply(str(body.get("content", "")), body.get("thread_id"))
                    return self._json(200, {"ok": True})
            except Exception as e:
                return self._json(500, {"detail": f"{type(e).__name__}: {e}"})
            self._json(404, {"detail": "not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="control-api", daemon=True).start()
    return server
