"""IRO's eyes: a client of edgewatch's emotion profile (branch local-cpu-emotion), which owns the camera.

edgewatch serves its state at GET /state: every visible face (box in camera pixels, smoothed
emotions, the dominant one after a 0.8 s hold, how long it has held) and its last 20 events
(face_entered, face_left, emotion_change, checkin). This client polls it, passes on only the events
it has not seen, and converts face boxes to positions the reflexes can use:

  x, y   centre of the face, -1 (left / top of the picture) .. +1 (right / bottom)
  size   face width as a fraction of the picture width (bigger = closer)

The camera's real picture size comes from GET /frame.jpg: edgewatch shrinks stream frames only when
they are larger than stream.max_side (800 in the IRO profile), so at 640x480 the JPEG has the
camera's size. configs/iro.toml's frame_width / frame_height are the fallback.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's start-of-frame header, without decoding it."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xFF:
            i += 1
            continue
        seg_len = int.from_bytes(data[i + 2:i + 4], "big")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if i + 9 > len(data):
                return None
            h = int.from_bytes(data[i + 5:i + 7], "big")
            w = int.from_bytes(data[i + 7:i + 9], "big")
            return (w, h) if w and h else None
        if seg_len < 2:
            return None
        i += 2 + seg_len
    return None


def side_of(x: float) -> str:
    return "left" if x < -0.33 else "right" if x > 0.33 else "centre"


def distance_of(size: float) -> str:
    return "close" if size > 0.28 else "near" if size > 0.14 else "far"


class Perception:
    def __init__(self, cfg: dict, on_update=None, clock=time.monotonic):
        p = cfg["perception"]
        self.enabled = bool(p.get("enabled", True))
        self.url = str(p["url"]).rstrip("/")
        self.period = 1.0 / max(0.5, float(p["poll_hz"]))
        self.stale_after_s = float(p["stale_after_s"])
        self.frame_size = (int(p["frame_width"]), int(p["frame_height"]))
        self.frame_size_measured = False
        self.on_update = on_update
        self.clock = clock
        self.state: dict | None = None
        self.ok = False
        self.error: str | None = "not polled yet"
        self._seen: set = set()
        self._frames = -1
        self._last_t = None
        self._t_changed = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ http
    def _get(self, path: str, timeout: float = 1.0) -> bytes:
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return r.read()

    def _learn_frame_size(self) -> None:
        try:
            size = jpeg_size(self._get("/frame.jpg", timeout=2.0))
        except (OSError, urllib.error.URLError):
            size = None
        if size:
            self.frame_size, self.frame_size_measured = size, True

    def ask(self, question: str, timeout: float = 120.0) -> dict:
        """edgewatch's POST /ask: a question about the live frame, answered by its VLM (when one is
        configured with emotion.describe.vlm)."""
        body = json.dumps({"question": question}).encode()
        req = urllib.request.Request(self.url + "/ask", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            detail = json.loads(e.read() or b"{}").get("detail", str(e))
            raise RuntimeError(detail) from None

    # ------------------------------------------------------------ polling
    def poll_once(self) -> list[dict] | None:
        """One GET /state. Returns the events not seen before, or None when edgewatch is unreachable."""
        try:
            st = json.loads(self._get("/state"))
        except (OSError, urllib.error.URLError, ValueError) as e:
            if self.ok:
                print(f"[iro] perception lost: {e}", flush=True)
            self.ok, self.error = False, f"{type(e).__name__}: {e}"
            return None
        return self.ingest(st)

    def ingest(self, st: dict, learn_size: bool = True) -> list[dict]:
        """One /state snapshot, polled or replayed (edgewatch emotion bench --states, which also
        records the picture size). Returns the events not seen before."""
        now = self.clock()
        if st.get("frame_size"):
            self.frame_size, self.frame_size_measured = tuple(st["frame_size"]), True
            learn_size = False
        frames = int(st.get("frames") or 0)
        restarted = not self.ok or frames < self._frames
        self._frames = frames
        events = st.get("events") or []
        keys = [(e.get("type"), e.get("t"), e.get("face")) for e in events]
        if restarted:  # (re)connected: what is already in the window is history, not news
            new = []
            if not self.ok:
                print(f"[iro] perception connected: {self.url}", flush=True)
            if learn_size:
                self._learn_frame_size()
        else:
            new = [e for e, k in zip(events, keys) if k not in self._seen]
        self._seen = set(keys)
        if st.get("t") != self._last_t:
            self._last_t, self._t_changed = st.get("t"), now
        self.state, self.ok, self.error = st, True, None
        return new

    def run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            new = self.poll_once()
            if new is not None and self.on_update:
                try:
                    self.on_update(self, new)
                except Exception as e:  # a bug in a consumer must not stop the eyes
                    print(f"[iro] perception consumer failed: {type(e).__name__}: {e}", flush=True)
            self._stop.wait(max(0.0, self.period - (time.monotonic() - t0)) if new is not None else 2.0)

    def start(self) -> None:
        if self.enabled and self._thread is None:
            self._thread = threading.Thread(target=self.run, name="perception", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------ what the camera sees
    def fresh(self) -> bool:
        """edgewatch answers and its frame clock is moving (a frozen camera reports no faces)."""
        return self.ok and self.state is not None and self.clock() - self._t_changed < self.stale_after_s

    def faces(self) -> list[dict]:
        """Visible faces, largest (closest) first, with positions in -1..1."""
        if not self.fresh():
            return []
        w, h = self.frame_size
        out = []
        for f in self.state.get("faces") or []:
            if not f.get("visible", True):
                continue
            bx, by, bw, bh = f["box"]
            x = max(-1.0, min(1.0, (bx + bw / 2) / w * 2 - 1))
            y = max(-1.0, min(1.0, (by + bh / 2) / h * 2 - 1))
            size = bw / w
            out.append({"id": f.get("id"), "x": round(x, 3), "y": round(y, 3), "size": round(size, 3),
                        "side": side_of(x), "distance": distance_of(size), "emotion": f.get("dominant"),
                        "confidence": f.get("confidence"), "for_s": f.get("for_s"),
                        "negative_for_s": f.get("negative_for_s"), "emotions": f.get("emotions")})
        return out

    def primary(self) -> dict | None:
        faces = self.faces()
        return faces[0] if faces else None

    def summary(self) -> dict:
        st = self.state or {}
        return {"ok": self.ok, "fresh": self.fresh(), "error": self.error, "url": self.url,
                "frame": list(self.frame_size), "frame_measured": self.frame_size_measured,
                "fps": st.get("fps"), "faces": self.faces(), "vlm": st.get("vlm")}
