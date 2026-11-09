"""IRO's body as MCP tools for the ZeroClaw agent (stdio, newline-delimited JSON-RPC 2.0).

ZeroClaw starts this as [[mcp.servers]] name = "iro", so the agent sees the tools as iro__<tool>.
Each call becomes a request to the body service's control API with source "agent", so it passes the
same arbiter as everything else: teleop wins, sleep and leases apply, driving is off unless allowed.

No MCP SDK is needed: the server answers initialize, ping, tools/list and tools/call, which is what
ZeroClaw's client uses (protocol 2024-11-05; newer versions a client asks for are accepted).

  python -m iro.mcp_server --control http://127.0.0.1:8770
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from .catalog import EXPRESSIONS, SCENES

SERVER_INFO = {"name": "iro", "version": "0.1.0"}
PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
INSTRUCTIONS = ("Tools that move IRO, a small nonverbal companion robot with animated eyes, a turning and "
                "lifting head, and sounds. Prefer one well-chosen scene to many small moves. If a tool "
                "says an operator (teleop) is in control, stop acting until told otherwise.")

LEVEL = {"type": "integer", "minimum": 1, "maximum": 3, "default": 2,
         "description": "strength: 1 mild, 2 normal, 3 strong"}

TOOLS = [
    {"name": "get_world_state",
     "description": "What IRO senses and is doing right now: who is in view and how they seem to feel, what "
                    "was said recently, whether IRO is asleep, its last action, and whether an operator is "
                    "in control.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "play_scene",
     "description": "React with one of IRO's expressive scenes (eyes + sound + head movement, a few seconds). "
                    "Scenes: " + "; ".join(f"{k}: {v}" for k, v in SCENES.items() if k not in ("sleep", "wake")),
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": "string", "enum": [k for k in SCENES if k not in ("sleep", "wake")]},
         "level": LEVEL}, "required": ["name"]}},
    {"name": "show_expression",
     "description": "Show an eye expression only, silently and without moving.",
     "inputSchema": {"type": "object", "properties": {
         "name": {"type": "string", "enum": [e.lower() for e in EXPRESSIONS if e not in ("SLEEP", "WAKE")]},
         "level": LEVEL,
         "seconds": {"type": "number", "minimum": 0.5, "maximum": 10, "default": 3}}, "required": ["name"]}},
    {"name": "look",
     "description": "Look toward IRO's own left or right, or back to the centre: the eyes only, or the head too. "
                    "Face tracking pauses for a few seconds afterwards.",
     "inputSchema": {"type": "object", "properties": {
         "direction": {"type": "string", "enum": ["left", "right", "center"]},
         "with_head": {"type": "boolean", "default": False},
         "amount": {"type": "string", "enum": ["small", "medium", "large"], "default": "medium",
                    "description": "how far the head turns (with_head only)"}}, "required": ["direction"]}},
    {"name": "set_head_height",
     "description": "Raise or lower IRO's head (percent of the lift; 90 is the normal rest height).",
     "inputSchema": {"type": "object", "properties": {
         "percent": {"type": "integer", "minimum": 10, "maximum": 100}}, "required": ["percent"]}},
    {"name": "set_sleep",
     "description": "Put IRO to sleep (sleepy eyes, head down, quiet; reflexes pause) or wake it up.",
     "inputSchema": {"type": "object", "properties": {"asleep": {"type": "boolean"}}, "required": ["asleep"]}},
    {"name": "set_reflexes",
     "description": "Turn IRO's automatic reflexes on or off: following the closest face with eyes and head, "
                    "and mirroring the person's emotions with scenes.",
     "inputSchema": {"type": "object", "properties": {
         "track_face": {"type": "boolean"}, "mirror_emotions": {"type": "boolean"}}}},
    {"name": "drive",
     "description": "Drive the wheels for a moment. Usually refused: driving is off for the agent until IRO has "
                    "safety sensors.",
     "inputSchema": {"type": "object", "properties": {
         "direction": {"type": "string", "enum": ["forward", "back", "left", "right"]},
         "seconds": {"type": "number", "minimum": 0.1, "maximum": 0.8, "default": 0.5}},
         "required": ["direction"]}},
    {"name": "stop",
     "description": "Stop every motor, sound and scene at once.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "ask_camera",
     "description": "Ask the camera's small vision model a question about what it sees now (slow; only works "
                    "when a vision model is configured).",
     "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
]


class Control:
    """The body service's control API."""

    def __init__(self, url: str, timeout: float = 20.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _req(self, method: str, path: str, payload: dict | None = None, timeout: float | None = None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            raw = r.read()
            return raw if r.headers.get_content_type() != "application/json" else json.loads(raw or b"{}")

    def summary(self) -> str:
        return self._req("GET", "/summary").decode()

    def cmd(self, action: str, args: dict | None = None) -> dict:
        return self._req("POST", "/cmd", {"source": "agent", "action": action, "args": args or {}})

    def ask(self, question: str) -> dict:
        return self._req("POST", "/ask", {"question": question}, timeout=150)


def call_tool(control: Control, name: str, args: dict) -> tuple[str, bool]:
    """-> (text for the model, is_error)"""
    def result(res: dict) -> tuple[str, bool]:
        return (res.get("result") or "done", False) if res.get("ok") else (f"refused: {res.get('reason')}", True)

    if name == "get_world_state":
        return control.summary(), False
    if name == "play_scene":
        return result(control.cmd("scene", {"name": args.get("name"), "level": args.get("level", 2)}))
    if name == "show_expression":
        return result(control.cmd("expression", {"name": args.get("name"), "level": args.get("level", 2),
                                                 "seconds": args.get("seconds", 3)}))
    if name == "look":
        if args.get("with_head"):
            return result(control.cmd("head", {"direction": args.get("direction"), "amount": args.get("amount", "medium")}))
        return result(control.cmd("look", {"direction": args.get("direction")}))
    if name == "set_head_height":
        return result(control.cmd("height", {"percent": args.get("percent")}))
    if name == "set_sleep":
        if "asleep" not in args:
            return "asleep (true or false) is required", True
        return result(control.cmd("sleep" if args["asleep"] else "wake"))
    if name == "set_reflexes":
        return result(control.cmd("reflexes", {k: bool(v) for k, v in args.items() if k in ("track_face", "mirror_emotions")}))
    if name == "drive":
        return result(control.cmd("drive", {"direction": args.get("direction"), "seconds": args.get("seconds", 0.5)}))
    if name == "stop":
        return result(control.cmd("stop"))
    if name == "ask_camera":
        q = str(args.get("question", "")).strip()
        if not q:
            return "question is required", True
        res = control.ask(q)
        if not res.get("ok"):
            return str(res.get("reason") or res), True
        return str(res.get("answer") or res.get("text") or json.dumps({k: v for k, v in res.items() if k != "ok"})), False
    return f"unknown tool {name!r}", True


def handle(control: Control, msg: dict) -> dict | None:
    """One JSON-RPC message -> the response, or None for notifications."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notifications/initialized, notifications/cancelled, ...
        return None
    params = msg.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        result = {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                  "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        try:
            text, is_error = call_tool(control, str(name), args if isinstance(args, dict) else {})
        except (urllib.error.URLError, OSError) as e:
            text, is_error = (f"IRO's body service is not answering at {control.url} ({getattr(e, 'reason', e)}); "
                              "it may be restarting"), True
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(control: Control, stdin=None, stdout=None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            if isinstance(msg, list):  # a batch
                outs = [r for r in (handle(control, m) for m in msg if isinstance(m, dict)) if r]
                out = outs or None
            else:
                out = handle(control, msg) if isinstance(msg, dict) else None
        if out is not None:
            stdout.write(json.dumps(out) + "\n")
            stdout.flush()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m iro.mcp_server", description=__doc__.split("\n\n")[0])
    ap.add_argument("--control", default=os.environ.get("IRO_CONTROL_URL", "http://127.0.0.1:8770"),
                    help="the body service's control API")
    args = ap.parse_args(argv)
    print(f"[iro mcp] serving IRO tools; body service at {args.control}", file=sys.stderr, flush=True)
    serve(Control(args.control))


if __name__ == "__main__":
    main()
