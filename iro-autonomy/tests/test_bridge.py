"""The agent bridge: signed delivery, one turn at a time, and what is worth the agent's time."""
import json
import time

from conftest import Clock, FakeWebhook, make_cfg, wait_for

from iro.backend.sim import SimBackend
from iro.body import Body
from iro.bridge import INSTRUCTION, Bridge, sign
from iro.perception import distance_of, side_of

SECRET = "test-secret-not-a-real-one"


class FakePerception:
    def __init__(self, faces=None):
        self.faces_ = faces or []

    def faces(self):
        return self.faces_


def face(fid=1, x=0.0, emotion="neutral", conf=0.9, for_s=5.0):
    return {"id": fid, "x": x, "y": 0.0, "size": 0.2, "side": side_of(x), "distance": distance_of(0.2),
            "emotion": emotion, "confidence": conf, "for_s": for_s}


def make(clock=None, url="http://127.0.0.1:9/none", **over):
    clock = clock or Clock()
    cfg = make_cfg(**{"bridge.webhook_url": url, **over})
    body = Body(SimBackend(echo=False), cfg, clock)
    return Bridge(cfg, SECRET, body, clock), body


def test_messages_are_signed_the_way_zeroclaw_checks_them(webhook):
    bridge, _ = make(url=webhook.url + "/iro")
    bridge.start()
    try:
        assert bridge.notify("speech", 'Heard someone say: "hello there".', 3)
        post = wait_for(lambda: webhook.posts and webhook.posts[0])
        assert post["path"] == "/iro"
        assert post["signature"] == sign(SECRET, post["raw"])
        msg = post["json"]
        assert msg["sender"] == "iro-senses" and msg["thread_id"] == "iro"
        assert "hello there" in msg["content"] and msg["content"].endswith(INSTRUCTION)
        wait_for(lambda: bridge.sent == 1)  # counted when the answer arrives, after the webhook recorded the post
        assert bridge.healthy() and bridge.sent == 1
    finally:
        bridge.close()


def test_one_turn_at_a_time_and_news_is_merged_while_waiting(webhook):
    bridge, _ = make(url=webhook.url + "/iro")
    bridge.start()
    try:
        bridge.notify("speech", "first", 3)
        wait_for(lambda: len(webhook.posts) == 1)
        bridge.notify("emotion", "second", 1)
        bridge.notify("speech", "third", 3)
        assert bridge.state()["pending"] == ["emotion", "speech"]
        assert len(webhook.posts) == 1  # the agent has not answered yet
        bridge.on_reply("Played comfort at level 2.")
        post = wait_for(lambda: len(webhook.posts) == 2 and webhook.posts[1])
        assert "second" in post["json"]["content"] and "third" in post["json"]["content"]
        assert bridge.state()["last_reply"]["text"] == "Played comfort at level 2."
    finally:
        bridge.close()


def test_a_silent_agent_does_not_block_the_bridge_forever(webhook):
    bridge, _ = make(time.monotonic, url=webhook.url + "/iro", **{"bridge.reply_timeout_s": 0.3})  # real time
    bridge.start()
    try:
        bridge.notify("speech", "first", 3)
        wait_for(lambda: len(webhook.posts) == 1)
        bridge.notify("speech", "second", 3)
        wait_for(lambda: len(webhook.posts) == 2, timeout=3)
    finally:
        bridge.close()


def test_nothing_goes_to_the_agent_while_teleop_is_in_control():
    bridge, body = make()
    body.request("teleop", "takeover")
    assert not bridge.notify("speech", "hello", 3)
    assert bridge.state()["pending"] == [] and bridge.skipped == 1


def test_a_wrong_secret_is_reported_and_marks_the_link_unhealthy():
    hook = FakeWebhook(status=401)
    try:
        bridge, _ = make(url=hook.url + "/iro")
        assert not bridge.send("hello")
        assert not bridge.healthy() and "secret" in bridge.last_error
    finally:
        hook.close()


def test_without_a_secret_the_bridge_is_off_and_says_why():
    cfg = make_cfg()
    bridge = Bridge(cfg, None, Body(SimBackend(echo=False), cfg, Clock()), Clock())
    assert not bridge.enabled and "secret" in bridge.disabled_reason
    assert not bridge.notify("speech", "hello", 3)


def test_what_is_worth_a_turn():
    clock = Clock()
    bridge, _ = make(clock)
    sad = face(emotion="sad", conf=0.8, for_s=1.0)
    bridge.on_perception(FakePerception([sad]), [])
    assert bridge._pending["kinds"] == ["arrival"]  # the first face since start
    clock.advance(1)
    bridge.on_perception(FakePerception([sad]), [])
    assert bridge._pending["kinds"] == ["arrival"]  # sad, but only for 1 s
    clock.advance(3)
    bridge.on_perception(FakePerception([face(emotion="sad", conf=0.8, for_s=4.0)]), [])
    assert bridge._pending["kinds"] == ["arrival", "emotion"]
    assert "looked sad for 4 s" in bridge._pending["lines"][-1]
    clock.advance(30)
    bridge.on_perception(FakePerception([face(emotion="sad", conf=0.8, for_s=34.0)]), [])
    assert bridge._pending["kinds"] == ["arrival", "emotion"]  # already told
    checkin = {"type": "checkin", "t": 40.0, "face": 1, "details": {"emotion": "sad", "for_s": 10, "streak": ["sad", "angry"]}}
    bridge.on_perception(FakePerception([face(emotion="angry", conf=0.5, for_s=1)]), [checkin])
    assert bridge._pending["kinds"][-1] == "checkin" and bridge._pending["priority"] == 3
    assert "sad, then angry" in bridge._pending["lines"][-1]


def test_leaving_and_quiet_are_told_once():
    clock = Clock()
    bridge, _ = make(clock)
    for _ in range(40):  # someone stays 40 s
        bridge.on_perception(FakePerception([face()]), [])
        clock.advance(1)
    bridge._pending = None
    clock.advance(6)
    bridge.on_perception(FakePerception([]), [])
    assert bridge._pending["kinds"] == ["left"]
    bridge._pending = None
    bridge.on_perception(FakePerception([]), [])
    assert bridge._pending is None
    clock.advance(600)
    bridge.on_perception(FakePerception([]), [])
    assert bridge._pending["kinds"] == ["quiet"]


def test_speech_carries_the_feeling_and_the_reflex_already_played():
    bridge, _ = make()
    bridge.on_speech("my day was so bad", {"feeling": "sad", "level": 2}, "comfort")
    line = bridge._pending["lines"][0]
    assert '"my day was so bad"' in line and "feeling: sad" in line and "already played comfort" in line
    bridge._pending = None
    bridge.on_speech("hm", None, "ack")  # one word: the reflex is enough
    assert bridge._pending is None


def test_the_message_ends_with_the_world_and_the_instruction():
    clock = Clock()
    cfg = make_cfg()
    bridge = Bridge(cfg, SECRET, Body(SimBackend(echo=False), cfg, clock), clock, describe=lambda: "awake; nobody in view")
    text = bridge.compose(["Heard someone say: \"hi\"."])
    assert text.splitlines() == ["[IRO senses]", 'Heard someone say: "hi".', "Now: awake; nobody in view", INSTRUCTION]
    json.dumps(text)
