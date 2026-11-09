"""The MCP server as ZeroClaw runs it: a child process speaking JSON-RPC lines on stdio, in front of a
real body service (sim backend) on a real port."""
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from conftest import free_port, make_cfg

from iro.backend.sim import SimBackend
from iro.service import Service

SRC = str(Path(__file__).resolve().parents[1] / "src")


@pytest.fixture
def service():
    port = free_port()
    cfg = make_cfg(**{"control.port": port, "perception.enabled": False, "bridge.enabled": False,
                      "speech.enabled": False})
    svc = Service(cfg, backend=SimBackend(echo=False))
    svc.start()
    yield svc, f"http://127.0.0.1:{port}"
    svc.close()


class McpChild:
    def __init__(self, control_url: str):
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.proc = subprocess.Popen([sys.executable, "-m", "iro.mcp_server", "--control", control_url],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", env=env)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.next_id = 0

    def _pump(self):
        for line in self.proc.stdout:
            self.lines.put(line)

    def notify(self, method: str, params: dict | None = None):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.next_id, "method": method,
                                          "params": params or {}}) + "\n")
        self.proc.stdin.flush()
        msg = json.loads(self.lines.get(timeout=10))
        assert msg["id"] == self.next_id
        return msg

    def call(self, tool: str, /, **arguments) -> tuple[str, bool]:
        res = self.request("tools/call", {"name": tool, "arguments": arguments})["result"]
        return res["content"][0]["text"], res["isError"]

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def test_zeroclaws_handshake_tools_and_calls(service):
    svc, url = service
    mcp = McpChild(url)
    try:
        init = mcp.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                          "clientInfo": {"name": "zeroclaw", "version": "test"}})["result"]
        assert init["protocolVersion"] == "2024-11-05" and "tools" in init["capabilities"]
        assert init["serverInfo"]["name"] == "iro"
        mcp.notify("notifications/initialized")
        tools = {t["name"]: t for t in mcp.request("tools/list")["result"]["tools"]}
        assert set(tools) == {"get_world_state", "play_scene", "show_expression", "look", "set_head_height",
                              "set_sleep", "set_reflexes", "drive", "stop", "ask_camera"}
        assert "comfort" in tools["play_scene"]["inputSchema"]["properties"]["name"]["enum"]
        assert mcp.request("ping")["result"] == {}

        text, err = mcp.call("play_scene", name="comfort", level=3)
        assert not err and text == "playing comfort at level 3"
        assert svc.backend.calls[-1] == ("scene", "comfort", 3, "")

        text, err = mcp.call("look", direction="left", with_head=True, amount="small")
        assert not err and svc.backend.calls[-1] == ("head", -55, 150)

        text, err = mcp.call("drive", direction="forward")
        assert err and "safety sensors" in text

        text, err = mcp.call("play_scene", name="moonwalk")
        assert err and "unknown scene" in text

        svc.command("teleop", "takeover")
        text, err = mcp.call("play_scene", name="happy")
        assert err and "teleop override" in text
        text, err = mcp.call("get_world_state")
        assert not err and "control: TELEOP" in text

        assert not mcp.call("stop")[1]  # stop is allowed even now
        assert mcp.request("resources/list")["error"]["code"] == -32601
    finally:
        mcp.close()


def test_a_missing_body_service_is_a_tool_error_not_a_crash():
    mcp = McpChild(f"http://127.0.0.1:{free_port()}")
    try:
        mcp.request("initialize", {"protocolVersion": "2025-06-18"})
        text, err = mcp.call("play_scene", name="happy")
        assert err and "not answering" in text
        assert mcp.proc.poll() is None
    finally:
        mcp.close()
