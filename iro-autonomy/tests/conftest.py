"""Test helpers: a fake clock, a config, and fake edgewatch / ZeroClaw-webhook HTTP servers.
No hardware, camera, model or network beyond 127.0.0.1."""
from __future__ import annotations

import json
import os
import socket
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from iro import config


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        self.t += dt
        return self.t


def make_cfg(**dotted) -> dict:
    """config.DEFAULTS with the sim backend and dotted overrides: make_cfg(**{"arbiter.teleop_hold_s": 5})."""
    cfg = config.load(None)
    config.set_dotted(cfg, "backend.kind", "sim")
    config.set_dotted(cfg, "decider.log", "")  # tests never write to ~/.local/share/iro
    for key, value in dotted.items():
        config.set_dotted(cfg, key, value)
    return cfg


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(cond, timeout: float = 5.0, step: float = 0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = cond()
        if value:
            return value
        time.sleep(step)
    raise AssertionError("condition not met in time")


def jpeg_header(width: int, height: int) -> bytes:
    """SOI, a JFIF APP0, a baseline SOF0 with the size, EOI: enough for a size probe."""
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = (b"\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big")
            + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01")
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def edge_face(fid: int, cx: float, cy: float = 240, w: float = 120, emotion: str | None = "neutral",
              conf: float | None = 0.9, for_s: float | None = 5.0, visible: bool = True) -> dict:
    """A face as edgewatch's FaceTrack.to_dict() reports it (box in camera pixels)."""
    return {"id": fid, "box": [cx - w / 2, cy - w / 2, w, w], "visible": visible, "dominant": emotion,
            "confidence": conf, "for_s": for_s, "negative_for_s": None, "emotions": None, "score": 0.95,
            "age_s": 10.0, "raw": emotion, "classified": 20}


class _Server:
    def __init__(self, handler_cls):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), handler_cls)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeEdgewatch(_Server):
    """GET /state and /frame.jpg like edgewatch's emotion profile."""

    def __init__(self, width: int = 640, height: int = 480):
        self.lock = threading.Lock()
        self.state = {"t": 0.0, "frames": 1, "fps": 15.0, "faces": [], "events": [], "detector": "yunet",
                      "source": "fake", "vlm": None}
        self.jpeg = jpeg_header(width, height)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/state":
                    with outer.lock:
                        outer.state["t"] = round(outer.state["t"] + 0.05, 2)  # the camera keeps running
                        outer.state["frames"] += 1
                        body, ctype = json.dumps(outer.state).encode(), "application/json"
                elif self.path == "/frame.jpg":
                    body, ctype = outer.jpeg, "image/jpeg"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        super().__init__(Handler)

    def update(self, faces=None, events=None) -> None:
        with self.lock:
            if faces is not None:
                self.state["faces"] = faces
            if events is not None:
                self.state["events"] = (self.state["events"] + events)[-20:]

    def event(self, kind: str, face: int, **details) -> dict:
        with self.lock:
            return {"type": kind, "t": round(self.state["t"] + 0.01, 2), "face": face, "text": kind, "details": details}


class FakeWebhook(_Server):
    """ZeroClaw's webhook channel: records each POST (raw body and headers) and answers `status`."""

    def __init__(self, status: int = 200):
        self.posts: list[dict] = []
        self.status = status
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.posts.append({"path": self.path, "raw": raw, "json": json.loads(raw),
                                    "signature": self.headers.get("X-Webhook-Signature")})
                self.send_response(outer.status)
                self.send_header("Content-Length", "0")
                self.end_headers()

        super().__init__(Handler)


@pytest.fixture
def edgewatch():
    s = FakeEdgewatch()
    yield s
    s.close()


@pytest.fixture
def webhook():
    s = FakeWebhook()
    yield s
    s.close()


# A fake ~/pi laid out as the architecture document describes it (folder map in section 9, calls in
# section 4), for the pi backend and doctor tests.
FAKE_PI = {
    "esp_link.py": """
        CALLS = []
        class Link:
            connected = True
            def __init__(self, name): self.name = name
            def send(self, line): CALLS.append((self.name, line)); return True
        _links = {}
        def get_link(name):
            return _links.setdefault(name, Link(name))
    """,
    "eyes/eyes.py": """
        from esp_link import get_link
        class Eyes:
            def __init__(self): self.link = get_link("EYES")
            def show(self, name, level=2, hold=False, ms=None): self.link.send(f"EMO:{name.upper()}:{level}:{ms}")
            def look(self, d): self.link.send(f"LOOK:{d.upper()}")
            def blink(self): self.link.send("BLINK")
    """,
    "head/head.py": """
        from esp_link import get_link
        class Head:
            def __init__(self): self.link = get_link("BODY")
            def turn(self, s, ms=1000): self.link.send(f"HEAD:{s},{ms}")
            def lift_to(self, p): self.link.send(f"LIFT:POS:{p}")
    """,
    "wheels/wheels.py": """
        from esp_link import get_link
        class Wheels:
            def __init__(self): self.link = get_link("BODY")
            def drive(self, l, r, ms=1500): self.link.send(f"DRIVE:{l},{r},{ms}")
            def stop(self): self.link.send("DRIVE:STOP")
    """,
    "speaker/sound_player.py": """
        class SoundPlayer:
            instances = 0
            def __init__(self):
                SoundPlayer.instances += 1
                self.busy = False
    """,
    "scenes.py": """
        import esp_link
        class Parts:
            def __init__(self, eyes, wheels, head): self.eyes, self.wheels, self.head = eyes, wheels, head
        class Director:
            def __init__(self, parts, sound): self.parts, self.sound, self.head_power = parts, sound, 100
            def play(self, name, level=2, hold=False): esp_link.CALLS.append(("director", f"play {name} {level} {hold}"))
            def stop(self): esp_link.CALLS.append(("director", "stop"))
            def set_head_power(self, delta):  # as on IRO: a change, clamped to 30-180 %
                esp_link.CALLS.append(("director", f"power {delta:+d}"))
                self.head_power = max(30, min(180, self.head_power + delta))
                return self.head_power
            def nudge_rest(self, delta): esp_link.CALLS.append(("director", f"rest {delta}"))
    """,
    "mic/listener.py": """
        import threading
        class Listener(threading.Thread):
            def __init__(self, on_heard, on_speech, is_muted):
                super().__init__(daemon=True)
                self.on_heard, self.is_muted = on_heard, is_muted
            def run(self):
                if not self.is_muted():
                    self.on_heard("hello robot")
    """,
    "mic/emotion_bank.py": """
        from collections import namedtuple
        Reading = namedtuple("Reading", "feeling scene level cue")
        def analyze(text):
            return Reading("sad", "comfort", 2, "bad day") if "bad" in text else Reading(None, None, 0, None)
    """,
}
FAKE_MODULES = ("esp_link", "scenes", "eyes", "eyes.eyes", "head", "head.head", "wheels", "wheels.wheels",
                "speaker", "speaker.sound_player", "mic", "mic.listener", "mic.emotion_bank")


@pytest.fixture
def fake_pi(tmp_path):
    for rel, code in FAKE_PI.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(code), encoding="utf-8")
    cwd, path_before = os.getcwd(), list(sys.path)
    yield tmp_path
    os.chdir(cwd)
    sys.path[:] = path_before
    for name in FAKE_MODULES:
        sys.modules.pop(name, None)
