"""`python -m iro doctor`: check every piece of the split, from ~/pi to the local model, and print the
~/pi signatures the pi backend relies on (backend/pi.py was written from the architecture document,
so the first doctor run on the robot is where they are confirmed).

It never opens the serial ports or the camera: it only imports, reads and asks over HTTP.
"""
from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
import socket
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from . import config as config_mod
from .perception import jpeg_size

PI_CONTRACT = [
    # (module, attribute, members the pi backend calls)
    ("scenes", "Director", ["__init__", "play", "stop", "set_head_power", "nudge_rest"]),
    ("scenes", "Parts", ["__init__"]),
    ("eyes.eyes", "Eyes", ["__init__", "show", "look", "blink"]),
    ("head.head", "Head", ["__init__", "turn", "lift_to"]),
    ("wheels.wheels", "Wheels", ["__init__", "drive", "stop"]),
    ("speaker.sound_player", "SoundPlayer", ["__init__", "busy?"]),  # ? = may be set in __init__
    ("mic.listener", "Listener", ["__init__"]),
    ("mic.emotion_bank", "analyze", []),
    ("esp_link", "get_link", []),
]


class Report:
    def __init__(self):
        self.fails = 0
        self.warns = 0

    def ok(self, text: str) -> None:
        print(f"  ok    {text}")

    def warn(self, text: str) -> None:
        self.warns += 1
        print(f"  warn  {text}")

    def fail(self, text: str) -> None:
        self.fails += 1
        print(f"  FAIL  {text}")

    def info(self, text: str) -> None:
        print(f"        {text}")


def _get(url: str, timeout: float = 2.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _port_open(url: str) -> bool:
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=1.0):
            return True
    except OSError:
        return False


def _signature(obj, member: str) -> str:
    try:
        target = obj if member in ("", "__init__") else getattr(obj, member)  # a class: its call signature
        if isinstance(target, property):
            return "(property)"
        return str(inspect.signature(target))
    except (TypeError, ValueError):
        return "(no signature)"


def check_pi(cfg: dict, r: Report) -> None:
    pi_dir = Path(cfg["backend"]["pi_dir"]).expanduser()
    if not (pi_dir / "scenes.py").is_file():
        r.fail(f"{pi_dir}/scenes.py not found (backend.pi_dir); the pi backend cannot start")
        return
    r.ok(f"the robot code in backend.pi_dir: {pi_dir}")
    sys.path.insert(0, str(pi_dir))
    cwd = os.getcwd()
    os.chdir(pi_dir)
    try:
        for module, attr, members in PI_CONTRACT:
            try:
                obj = getattr(importlib.import_module(module), attr)
            except Exception as e:
                (r.warn if module.startswith("mic.") else r.fail)(f"{module}.{attr}: {type(e).__name__}: {e}")
                continue
            if not members:
                r.ok(f"{module}.{attr}{_signature(obj, '')}")
                continue
            names = [m.rstrip("?") for m in members]
            missing = [m for m in members if not m.endswith("?") and m != "__init__" and not hasattr(obj, m)]
            maybe = [m[:-1] for m in members if m.endswith("?") and not hasattr(obj, m[:-1])]
            sigs = ", ".join(f"{m}{_signature(obj, m)}" for m in names if m not in missing and m not in maybe)
            if missing:
                r.fail(f"{module}.{attr} has no {', '.join(missing)}; adapt src/iro/backend/pi.py")
            else:
                r.ok(f"{module}.{attr}")
            r.info(sigs.replace("__init__", attr))
            if maybe:
                r.info(f"not on the class (fine if set in __init__): {', '.join(maybe)}")
    finally:
        os.chdir(cwd)
    if shutil.which("pgrep"):
        out = subprocess.run(["pgrep", "-af", "teleop.py|companion.py|main_loop|live_view.py"],
                             capture_output=True, text=True).stdout.strip()
        others = [l for l in out.splitlines() if "iro" not in l]
        if others:
            r.fail("another program owns the boards or the camera; stop it first:\n          " + "\n          ".join(others))
        else:
            r.ok("no teleop.py / companion.py / live_view.py running")


def check_camera(r: Report) -> None:
    by_id = Path("/dev/v4l/by-id")
    if by_id.is_dir():
        cams = sorted(p.name for p in by_id.iterdir() if p.name.endswith("index0"))
        if cams:
            r.ok("cameras: " + ", ".join(cams))
            r.info("use the /dev/v4l/by-id path as IRO_CAMERA: /dev/video numbers can change between boots")
        else:
            r.warn("no USB camera under /dev/v4l/by-id")


def check_ears(cfg: dict, r: Report) -> None:
    d = cfg["sound_direction"]
    if not d["enabled"]:
        r.ok("voice direction off (sound_direction.enabled); try `python -m iro hear-where` first")
        return
    try:
        import numpy  # noqa: F401
    except ImportError:
        r.fail("voice direction needs numpy in this Python")
    if not shutil.which("arecord"):
        r.fail("arecord not found (alsa-utils)")
        return
    devices = subprocess.run(["arecord", "-L"], capture_output=True, text=True).stdout.split()
    if d["device"] not in devices and not str(d["device"]).startswith(("hw:", "plughw:", "dsnoop:")):
        r.fail(f"ALSA device {d['device']!r} not defined: see configs/asound.conf.example")
    else:
        r.ok(f"voice direction on {d['device']}, mics {float(d['mic_spacing_m']) * 100:.0f} cm apart")
    if cfg["speech"]["enabled"]:
        r.warn("speech and voice direction both read the microphones: the Listener must use a shared "
               "(dsnoop) device, or set speech.enabled = false")


def _plural(n, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _report_vision(st: dict, r: Report) -> None:
    """The vision settings and the person check; older edgewatch versions send neither."""
    s = st.get("settings") or {}
    if "score_threshold" in s:
        threads = s.get("opencv_threads")
        threads_text = "auto OpenCV threads" if threads == "auto" else _plural(threads, "OpenCV thread")
        capped = " (capped)" if s.get("enforce_fps") else ""
        r.info(f"vision: {st.get('detector')} at {s['score_threshold']}, faces from {s.get('min_face_px')} px, "
               f"{threads_text}, camera {s.get('camera_fps')} fps{capped}, {st.get('capped', 0)} frames capped")
    if "person" not in st:
        return
    p = st["person"]
    if p is None:
        r.info("person check off")
    elif p.get("error"):
        r.warn(f"person check: {p['error']}")
    elif p.get("calls") == 0 or ("t" in p and p["t"] is None):
        r.info(f"person check every {p.get('every_s')} s: waiting for its first result")
    elif p.get("age_s") is not None and p.get("every_s") is not None and p["age_s"] > 4 * p["every_s"]:
        r.warn(f"person check: last result {p['age_s']} s ago (expected every {p['every_s']} s)")
    else:
        ms = p.get("ms_p50")
        timing = f", {ms:.0f} ms per call" if ms is not None else ""
        r.ok(f"person check every {p.get('every_s')} s: {_plural(p.get('count'), 'person')}{timing}, "
             f"last {p.get('age_s')} s ago")


def check_perception(cfg: dict, r: Report) -> None:
    url = cfg["perception"]["url"].rstrip("/")
    try:
        st = json.loads(_get(url + "/state"))
    except Exception as e:
        r.fail(f"edgewatch not answering at {url} ({e}); start iro-perception")
        return
    faces = st.get("faces") or []
    r.ok(f"edgewatch at {url}: {st.get('fps')} fps, detector {st.get('detector')}, emotion model "
         f"{st.get('classifier')}, {len(faces)} face(s), source {st.get('source')}")
    r.info(f"emotions: {', '.join(st.get('emotions') or [])}; detector {st.get('det_ms')} ms, "
           f"emotion model {st.get('emo_ms')} ms per frame (switch: IRO_EMOTION_CONFIG in ~/.config/iro/iro.env)")
    _report_vision(st, r)
    try:
        size = jpeg_size(_get(url + "/frame.jpg"))
        r.ok(f"camera picture {size[0]}x{size[1]}" if size else "frame.jpg has no size")
    except Exception as e:
        r.warn(f"no frame yet ({e})")


def check_decider(cfg: dict, r: Report) -> None:
    """Laya: its Python, its model, and one timed decision on this CPU."""
    from .decider import Decider, LayaProcess, Situation, edgewatch_python

    d = cfg["decider"]
    if not d["enabled"]:
        r.ok("decider off (decider.enabled): the reflex table picks scenes")
        return
    py = edgewatch_python(d)
    if not py.exists():
        r.fail(f"no {py}: the decider runs Laya with edgewatch's venv (decider.python)")
        return
    laya = LayaProcess(cfg)
    if not Path(laya.model_dir).is_dir():
        if cfg["backend"]["kind"] == "pi":  # on the robot: converting Laya there means minutes of full load
            how = ("copy Laya's files from the laptop (iro-autonomy/scripts/iro_send.py --models, "
                   "handoff/iro-bringup-runbook.md step 5)")
        else:
            how = "python -m edgewatch --config configs/local.yaml laya install"
        r.fail(f"no Laya model at {laya.model_dir}: {how}")
        return
    if not laya.start():
        r.fail(f"Laya did not start: {laya.error}")
        return
    try:
        body = type("NoBody", (), {"request": lambda *a, **k: {"ok": True}})()
        dec = Decider(body, cfg, laya=laya, background=False)
        sit = Situation("sad", 1, "sad", 2, "A person is near IRO, in front of IRO. They have been with IRO for "
                        "20 seconds. Their face looks sad for 3 seconds. Emotion scores: sad 60%, neutral 25%, "
                        "fear 10%.", 0.0)
        times = []
        for _ in range(3):
            answer, ms, err = dec.ask(sit)
            if err:
                r.fail(f"Laya failed: {err}")
                return
            times.append(ms)
        top = sorted(answer["probabilities"].items(), key=lambda kv: -kv[1])[:3]
        r.ok(f"Laya {laya.model}: {min(times):.0f}-{max(times):.0f} ms per decision on this CPU "
             f"({d['threads']} threads); a sad face -> " + ", ".join(f"{k} {v:.0%}" for k, v in top))
        if min(times) / 1000 > float(d["max_age_s"]) / 2:
            r.warn(f"Laya takes over half of decider.max_age_s ({d['max_age_s']} s): many answers will be stale")
    finally:
        laya.close()


def check_body(cfg: dict, r: Report) -> None:
    c = cfg["control"]
    url = f"http://{c['host']}:{c['port']}"
    try:
        _get(url + "/health")
        r.ok(f"body service answering at {url}")
        state = json.loads(_get(url + "/state"))
        agent = state.get("agent", {})
        if agent.get("enabled"):
            r.ok(f"agent bridge on: sent {agent.get('sent')}, failed {agent.get('failed')}"
                 + (f", last error: {agent['last_error']}" if agent.get("last_error") else ""))
        else:
            r.warn(f"agent bridge off: {agent.get('disabled_reason')}")
    except Exception:
        r.warn(f"body service not running at {url} (python -m iro body, or systemctl --user start iro-body)")


def check_agent(cfg: dict, zc_dir: Path, r: Report) -> None:
    secret = config_mod.webhook_secret(cfg)
    if secret:
        r.ok("webhook secret present")
    else:
        r.fail(f"no webhook secret: set ${cfg['bridge']['secret_env']} or write {cfg['bridge']['secret_file']}")
    exe = shutil.which("zeroclaw") or next((str(p) for p in [Path.home() / ".cargo/bin/zeroclaw"] if p.exists()), None)
    if exe:
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as e:
            ver = f"? ({e})"
        r.ok(f"zeroclaw {ver} at {exe}")
    else:
        r.warn("zeroclaw not on PATH (see README: install ZeroClaw on the Pi)")
    zc_cfg = zc_dir / "config.toml"
    model, ollama = None, "http://127.0.0.1:11434"
    if zc_cfg.is_file():
        try:
            zc = tomllib.loads(zc_cfg.read_text(encoding="utf-8"))
            hook = zc.get("channels", {}).get("webhook", {}).get("senses", {})
            if secret and hook.get("secret") and hook.get("secret") != secret:
                r.fail("ZeroClaw's [channels.webhook.senses].secret differs from IRO's: every message will get 401")
            elif hook:
                r.ok(f"ZeroClaw config {zc_cfg}: webhook on port {hook.get('port')}{hook.get('listen_path', '')}")
            prov = zc.get("providers", {}).get("models", {}).get("ollama", {}).get("local", {})
            model, ollama = prov.get("model"), prov.get("uri", ollama)
        except Exception as e:
            r.warn(f"cannot read {zc_cfg}: {e}")
    else:
        r.warn(f"no ZeroClaw config at {zc_cfg} (scripts/install_pi.sh renders configs/zeroclaw.toml there)")
    if exe and zc_cfg.is_file():  # ZeroClaw's own validation of the config it will run with
        try:
            out = subprocess.run([exe, "--config-dir", str(zc_dir), "doctor"], capture_output=True, text=True,
                                 timeout=60)
            tail = (out.stdout + out.stderr).strip().splitlines()[-12:]
            (r.ok if out.returncode == 0 else r.warn)(f"zeroclaw doctor exited {out.returncode}")
            for line in tail:
                r.info(line)
        except Exception as e:
            r.warn(f"zeroclaw doctor did not run: {e}")
    if _port_open(cfg["bridge"]["webhook_url"]):
        r.ok(f"ZeroClaw webhook listening at {cfg['bridge']['webhook_url']}")
    else:
        r.warn(f"nothing listening at {cfg['bridge']['webhook_url']} (is the iro-agent service running?)")
    try:
        tags = json.loads(_get(ollama.rstrip("/") + "/api/tags"))
        names = [m.get("name") for m in tags.get("models", [])]
        if model and not any(n == model or n.split(":")[0] == model for n in names):
            r.fail(f"Ollama at {ollama} has no {model}: ollama pull {model}")
        else:
            r.ok(f"Ollama at {ollama}: {', '.join(names) or 'no models'}")
    except Exception as e:
        r.warn(f"Ollama not answering at {ollama} ({e})")


def run(cfg: dict, zeroclaw_dir: str | None = None) -> int:
    r = Report()
    print("IRO doctor")
    if sys.version_info < (3, 11):
        r.fail(f"Python {sys.version.split()[0]}: 3.11 or newer is needed")
    else:
        r.ok(f"Python {sys.version.split()[0]}")
    kind = cfg["backend"]["kind"]
    print(f"\nbody (backend {kind})")
    if kind == "pi":
        check_pi(cfg, r)
    else:
        r.ok("sim backend: nothing to check")
    print("\nears")
    check_ears(cfg, r)
    print("\neyes (edgewatch)")
    check_camera(r)
    check_perception(cfg, r)
    print("\ndecider (Laya)")
    check_decider(cfg, r)
    print("\nbody service")
    check_body(cfg, r)
    print("\nbrain (ZeroClaw + Ollama)")
    check_agent(cfg, Path(zeroclaw_dir or "~/.config/iro/zeroclaw").expanduser(), r)
    print(f"\n{r.fails} failure(s), {r.warns} warning(s)")
    return 1 if r.fails else 0
