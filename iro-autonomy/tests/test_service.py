"""The whole split on one machine: fake edgewatch -> body service (sim) -> reflexes and a fake ZeroClaw
webhook, plus the HTTP API the MCP server, teleop and ZeroClaw's replies use."""
import json
import urllib.request

import pytest
from conftest import edge_face, free_port, make_cfg, wait_for

from iro.backend.sim import SimBackend
from iro.bridge import sign
from iro.service import Service

SECRET = "service-test-secret"


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read()


@pytest.fixture
def running(edgewatch, webhook, monkeypatch):
    monkeypatch.setenv("IRO_WEBHOOK_SECRET", SECRET)
    port = free_port()
    cfg = make_cfg(**{"control.port": port, "perception.url": edgewatch.url, "perception.poll_hz": 20,
                      "bridge.webhook_url": webhook.url + "/iro", "speech.enabled": False})
    svc = Service(cfg, backend=SimBackend(echo=False))
    svc.start()
    yield svc, f"http://127.0.0.1:{port}"
    svc.close()


def test_a_sad_face_gets_a_reflex_now_and_the_agent_hears_about_it(running, edgewatch, webhook):
    svc, url = running
    wait_for(lambda: svc.perception.ok)
    edgewatch.update(faces=[edge_face(3, cx=330, emotion="sad", conf=0.8, for_s=4.0)])
    edgewatch.update(events=[edgewatch.event("emotion_change", 3, **{"from": "neutral", "to": "sad", "confidence": 0.8})])
    wait_for(lambda: ("scene", "comfort", 2, "") in svc.backend.calls)  # the reflex, within a poll

    first = wait_for(lambda: webhook.posts and webhook.posts[0])  # "someone came into view"
    assert first["signature"] == sign(SECRET, first["raw"]) and "came into view" in first["json"]["content"]
    # the sad face is told in the same message or, after the agent's reply, in the next one
    assert post(url + "/agent/reply", {"content": "Played hello."})["ok"]
    wait_for(lambda: any("looked sad for 4 s" in p["json"]["content"] for p in webhook.posts))

    summary = get(url + "/summary").decode()
    assert "control: autonomous" in summary and "face #3 at the centre" in summary and "sad 80%" in summary


def test_teleop_over_http_wins_and_speech_reaches_the_agent(running, webhook):
    svc, url = running
    assert post(url + "/cmd", {"source": "teleop", "action": "scene", "args": {"name": "yes", "level": 1}})["ok"]
    res = post(url + "/cmd", {"source": "agent", "action": "scene", "args": {"name": "happy"}})
    assert not res["ok"] and "teleop" in res["reason"]
    assert post(url + "/hear", {"text": "this is a test"})["ok"]
    assert webhook.posts == []  # nothing goes to the agent while an operator is in control

    assert post(url + "/cmd", {"source": "teleop", "action": "release"})["ok"]
    res = post(url + "/hear", {"text": "I am so happy today"})
    assert res["ok"] and res["reflex"] == "ack"
    msg = wait_for(lambda: webhook.posts and webhook.posts[-1])["json"]["content"]
    assert '"I am so happy today"' in msg and "already played ack" in msg

    state = wait_for(lambda: (s := json.loads(get(url + "/state")))["agent"]["sent"] >= 1 and s)
    assert state["body"]["control"] == "autonomous"
    assert state["heard"][-1]["text"] == "I am so happy today"


def test_a_voice_direction_turns_iro_and_shows_in_what_the_agent_reads(running):
    svc, url = running
    svc.on_voice(-45.0)  # nobody in view: the fake edgewatch has no faces
    assert ("look", "left") in svc.backend.calls and svc.body.head_offset_ms < 0
    assert "voice heard from IRO's left (-45 deg)" in get(url + "/summary").decode()
    assert json.loads(get(url + "/state"))["voices"][-1]["did"] == "turned left 45 deg"
