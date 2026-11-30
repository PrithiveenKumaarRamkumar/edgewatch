"""python -m iro [--config configs/iro.toml] [--set key=value] [--backend pi|sim] <command>

  body        the body service: owns the boards, runs the reflexes, talks to the agent (systemd: iro-body)
  teleop      the operator's keyboard; always wins over autonomy
  mcp         IRO's tools for ZeroClaw over stdio (same as python -m iro.mcp_server)
  state       what IRO knows right now (--json for everything)
  say TEXT    pretend IRO heard TEXT (test speech without a microphone)
  cmd ACTION [key=value ...]   one command, as the agent by default (--source teleop|reflex)
  doctor      check ~/pi, the camera, edgewatch, the body service, ZeroClaw and Ollama
  hear-where  print where voices come from (head mics), to check the sign and mic spacing
  acceptance  a short timed run on the robot with a temperature guard (starts and stops the systemd units)
  laya-bench  compare the emotion models (--emotion deepface|fer|both) as inputs to Laya's scene choices
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import config as config_mod
from .acceptance import DEFAULT_UNITS

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "iro.toml"


def _control_url(cfg: dict) -> str:
    c = cfg["control"]
    return f"http://{c['host']}:{c['port']}"


def _call(url: str, path: str, payload: dict | None = None) -> bytes:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read()
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"body service not answering at {url} ({getattr(e, 'reason', e)}): start it with `python -m iro body`")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m iro", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG) if DEFAULT_CONFIG.exists() else None,
                    help="TOML config (default: configs/iro.toml of this checkout)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config key, e.g. tracking.head_sign=-1")
    ap.add_argument("--backend", choices=["pi", "sim"], help="shortcut for --set backend.kind=...")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("body", help="run the body service")
    p.add_argument("--no-perception", action="store_true", help="run without edgewatch")
    p.add_argument("--no-agent", action="store_true", help="run without the ZeroClaw bridge")
    p = sub.add_parser("teleop", help="keyboard control (always wins)")
    p.add_argument("--keep", action="store_true", help="keep control after quitting (autonomy resumes after the hold time)")
    sub.add_parser("mcp", help="MCP server for ZeroClaw (stdio)")
    p = sub.add_parser("state", help="what IRO knows right now")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("say", help="pretend IRO heard a sentence")
    p.add_argument("text", nargs="+")
    p = sub.add_parser("cmd", help="send one command")
    p.add_argument("action")
    p.add_argument("args", nargs="*", metavar="KEY=VALUE")
    p.add_argument("--source", default="agent", choices=["agent", "teleop", "reflex"])
    p = sub.add_parser("hear-where", help="print voice directions from the head microphones")
    p.add_argument("--seconds", type=float, help="stop after this long (default: Ctrl+C)")
    p = sub.add_parser("laya-bench", help="Laya's scene choices on each emotion model, same clip")
    p.add_argument("--video", help="a clip with faces (python -m edgewatch emotion record ...)")
    p.add_argument("--emotion", choices=["deepface", "fer", "both"], default="both",
                   help="deepface: YuNet 0.7 + deepface (configs/iro_deepface.yaml); fer: YuNet 0.7 + FER-Plus "
                        "(configs/iro_fer.yaml); both (default)")
    p.add_argument("--states", action="append", default=[], metavar="MODEL=PATH",
                   help="replay saved states instead of running edgewatch (repeatable)")
    p.add_argument("--every", type=float, default=0.2, help="seconds between saved states (default 0.2)")
    p.add_argument("--latency-scale", type=float, default=1.0,
                   help="multiply Laya's measured time, e.g. 2.5 to imitate a slower CPU")
    p.add_argument("--out", help="report folder (default runs/<time>-laya-bench)")
    p = sub.add_parser("acceptance", help="short timed run with a temperature guard")
    p.add_argument("--seconds", type=float, default=120.0, help="scored time after the warm-up (default 120)")
    p.add_argument("--warmup", type=float, default=20.0, help="seconds not scored (default 20)")
    p.add_argument("--max-temp", type=float, default=85.0, help="stop the units at this temperature, C (default 85)")
    p.add_argument("--poll-hz", type=float, default=2.0, help="/state polls per second (default 2)")
    p.add_argument("--units", nargs="+", default=DEFAULT_UNITS, help="systemd user units to run (default: iro-perception iro-body)")
    p.add_argument("--no-start", action="store_true", help="start nothing and stop nothing, except that the temperature guard still stops the units")
    p.add_argument("--out", help="report folder (default runs/<time>-acceptance)")
    p.add_argument("--note", help="text for the report about what the tool cannot see, e.g. 'no cooler, phone charger'")
    p = sub.add_parser("doctor", help="check the setup")
    p.add_argument("--zeroclaw-dir", default="~/.config/iro/zeroclaw")
    a = ap.parse_args(argv)

    overrides = list(a.set)
    if a.backend:
        overrides.append(f'backend.kind="{a.backend}"')
    if a.command == "body":
        if a.no_perception:
            overrides.append("perception.enabled=false")
        if a.no_agent:
            overrides.append("bridge.enabled=false")
    cfg = config_mod.load(a.config, overrides)
    url = _control_url(cfg)

    if a.command == "body":
        from .service import Service

        Service(cfg).run_forever()
    elif a.command == "teleop":
        from .teleop import Teleop

        Teleop(url, float(cfg["arbiter"]["teleop_hold_s"])).run(keep_control=a.keep)
    elif a.command == "mcp":
        from . import mcp_server

        mcp_server.main(["--control", url])
    elif a.command == "state":
        if a.json:
            print(json.dumps(json.loads(_call(url, "/state")), indent=2))
        else:
            print(_call(url, "/summary").decode())
    elif a.command == "say":
        print(json.dumps(json.loads(_call(url, "/hear", {"text": " ".join(a.text)}))))
    elif a.command == "cmd":
        args = {}
        for item in a.args:
            key, sep, raw = item.partition("=")
            if not sep:
                sys.exit(f"{item!r} is not key=value")
            args[key] = config_mod.parse_value(raw)
        res = json.loads(_call(url, "/cmd", {"source": a.source, "action": a.action, "args": args}))
        print(json.dumps(res))
        return 0 if res.get("ok") else 1
    elif a.command == "hear-where":
        import time

        from .doa import Ears

        def voice(angle: float) -> None:
            print(f"  VOICE {angle:+6.1f} deg: IRO's {'right' if angle > 0 else 'left'}", flush=True)

        ears = Ears(cfg, voice)
        print(f"listening on {ears.device} ({ears.finder.fs} Hz, mics {ears.finder.spacing * 100:.0f} cm apart); "
              "speak from IRO's left, then its right. Ctrl+C stops.", flush=True)
        ears.start()
        end = time.monotonic() + a.seconds if a.seconds else None
        try:
            while end is None or time.monotonic() < end:
                time.sleep(0.5)
                w = ears.finder.last_window
                if ears.error:
                    sys.exit(f"arecord: {ears.error}")
                if w.get("voiced"):
                    print(f"  level {w['rms']:7.0f} (floor {w['floor']:.0f})  angle {w.get('angle', 0):+6.1f}  "
                          f"sharpness {w.get('sharpness', 0):5.1f}", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            ears.close()
    elif a.command == "laya-bench":
        from . import laya_bench

        laya_bench.run(cfg, a.video, a.emotion, a.states, a.every, a.latency_scale, a.out, config_path=a.config)
    elif a.command == "acceptance":
        from . import acceptance

        return acceptance.run(cfg, a, acceptance.RealIO(cfg["perception"]["url"], _control_url(cfg)))
    elif a.command == "doctor":
        from . import doctor

        return doctor.run(cfg, a.zeroclaw_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
