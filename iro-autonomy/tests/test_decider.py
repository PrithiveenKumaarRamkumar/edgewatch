"""The decider: situations, menus, the confidence gate, the never rule, the stale guard, the arbiter,
the reflex hand-over, operator logging, the Laya worker protocol and the replay benchmark."""
import json
import sys

import pytest
from conftest import Clock, make_cfg

from iro.backend.sim import SimBackend
from iro.body import Body
from iro.decider import NOTHING, Decider, LayaProcess, Situation, describe, spectrum, spread
from iro.reflex import Reflex


class FakeLaya:
    """Answers with fixed probabilities per situation menu; records what it was asked."""

    def __init__(self, picks=None, top=0.7, ms=500.0):
        self.picks = picks or {}
        self.top = top
        self.ms = ms
        self.asked = []
        self.model = "fake-laya"

    def choose(self, state, question):
        self.asked.append((state, question))
        opts = list(question["criteria"])
        pick = next((p for p in self.picks.get(tuple(opts), []) if p in opts), opts[0])
        probs = {o: (self.top if o == pick else (1 - self.top) / (len(opts) - 1)) for o in opts}
        return {"choice": pick, "probabilities": probs, "confidence": 0.5}, self.ms


def face(fid=1, x=0.0, emotion="neutral", conf=0.8, for_s=2.0, emotions=None, size=0.2):
    return {"id": fid, "x": x, "y": 0.0, "size": size, "side": "centre", "distance": "near", "emotion": emotion,
            "confidence": conf, "for_s": for_s, "negative_for_s": None,
            "emotions": emotions or {emotion: conf, "neutral": round(1 - conf, 3)}}


def make(clock=None, laya=None, **over):
    clock = clock or Clock()
    cfg = make_cfg(**{"decider.enabled": True, **over})
    body = Body(SimBackend(echo=False), cfg, clock)
    d = Decider(body, cfg, laya=laya or FakeLaya(), clock=clock, background=False)
    d.start()
    return d, body, clock


def test_an_arrival_then_a_held_emotion_each_get_one_decision():
    d, body, clock = make()
    sit = d.read([face(emotion="happy", for_s=0.2)], [{"type": "face_entered", "face": 1}], clock())
    assert sit.kind == "arrived" and "just came into view" in sit.text
    clock.advance(2)
    assert d.read([face(emotion="happy", for_s=2.2)], [], clock()) is None  # min_gap_s
    clock.advance(6)
    sit = d.read([face(emotion="happy", for_s=8)], [], clock())
    assert sit.kind == "happy" and "happy 80%" in sit.text and sit.level == 2
    clock.advance(10)
    assert d.read([face(emotion="happy", for_s=18)], [], clock()) is None  # once per face per cooldown


def test_the_menu_is_short_and_reaches_laya_with_the_whole_emotion_spectrum():
    laya = FakeLaya()
    d, body, clock = make(laya=laya)
    sad = face(emotion="sad", conf=0.62, emotions={"sad": 0.62, "neutral": 0.21, "fear": 0.09, "happy": 0.08})
    d.read([sad], [], clock())  # the arrival
    clock.advance(7)
    rec = d.decide(d.read([sad], [], clock()), faces=[sad])
    state, q = laya.asked[-1]
    assert q["type"] == "choice" and list(q["criteria"]) == ["comfort", "listen", "shy", NOTHING]
    assert "sad 62%, neutral 21%, fear 9%" in state and "classifier" not in state
    assert rec["outcome"] == "played" and ("scene", "comfort", 1, "") in body.backend.calls


def test_an_unsure_or_failed_laya_falls_back_to_the_reflex_table():
    d, body, clock = make(laya=FakeLaya(top=0.3, picks={("comfort", "listen", "shy", NOTHING): ["shy"]}))
    rec = d.decide(Situation("sad", 1, "sad", 2, "x", clock()), faces=[face(emotion="sad")])
    assert rec["by"] == "table" and rec["scene"] == "comfort" and rec["why"].startswith("Laya unsure (shy 30%)")
    clock.advance(10)
    rec = d.decide(Situation("watching", 1, "neutral", 1, "x", clock()), faces=[face()])
    assert rec["outcome"] == "waited" and rec["scene"] == NOTHING  # the table has nothing for this

    class Broken(FakeLaya):
        def choose(self, state, question):
            from iro.decider import LayaError
            raise LayaError("worker exited")

    d2, body2, clock2 = make(laya=Broken())
    rec = d2.decide(Situation("arrived", 1, "happy", 1, "x", clock2()), faces=[face(emotion="happy")])
    assert rec["by"] == "table" and rec["scene"] == "hello" and "Laya failed: worker exited" in rec["why"]


def test_unsure_nothing_and_chosen_nothing_mean_no_scene():
    d, body, clock = make(laya=FakeLaya(top=0.3), **{"decider.unsure": "nothing"})
    assert d.decide(Situation("happy", 1, "happy", 2, "x", clock()), faces=[face(emotion="happy")])["outcome"] == "waited"
    d2, body2, clock2 = make(laya=FakeLaya(picks={("happy", "laugh", "excited", "cheer", NOTHING): [NOTHING]}))
    rec = d2.decide(Situation("happy", 1, "happy", 2, "x", clock2()), faces=[face(emotion="happy")])
    assert rec["outcome"] == "waited" and rec["why"] == "chose nothing"
    assert "scene" not in body.backend.names() + body2.backend.names()


def test_never_rule_overrides_the_menu_and_laya():
    # a menu edited to include annoyed, and Laya choosing it at an angry face: the next best plays
    laya = FakeLaya(picks={("annoyed", "shy", NOTHING): ["annoyed"]})
    d, body, clock = make(laya=laya, **{"decider.menus.angry": ["annoyed", "shy", NOTHING]})
    rec = d.decide(Situation("angry", 1, "angry", 2, "x", clock()), faces=[face(emotion="angry")])
    assert rec["answer"] == "annoyed" and rec["scene"] == "shy" and rec["outcome"] == "played"
    assert "never played at a angry face" in rec["why"]


def test_menus_cannot_offer_sleep_wake_ack_or_unknown_scenes():
    for bad in ("sleep", "ack", "answer", "dance"):
        with pytest.raises(ValueError, match="not offerable"):
            make(**{"decider.menus.happy": ["happy", bad]})


def test_stale_answers_are_dropped():
    d, body, clock = make()
    sit = Situation("sad", 1, "sad", 2, "x", clock())
    assert d.decide(sit, faces=[])["why"] == "stale: that face left"
    assert d.decide(sit, faces=[face(emotion="happy")])["why"] == "stale: the face now looks happy"
    clock.advance(10)
    assert d.decide(sit, faces=[face(emotion="sad")])["why"].startswith("stale: answer 10.0 s")
    assert body.backend.calls == []


def test_teleop_sleep_and_the_agent_win_over_the_decider():
    d, body, clock = make()
    sit = lambda: Situation("happy", 1, "happy", 2, "x", clock())  # noqa: E731
    body.request("teleop", "scene", {"name": "yes"})
    assert d.decide(sit(), faces=[face(emotion="happy")])["outcome"] == "refused"
    body.request("teleop", "release")
    body.request("agent", "scene", {"name": "think"})
    assert "agent" in d.decide(sit(), faces=[face(emotion="happy")])["why"]
    clock.advance(60)
    body.request("agent", "sleep")
    assert d.decide(sit(), faces=[face(emotion="happy")])["why"] == "asleep"
    assert body.request("decider", "look", {"direction": "left"})["reason"] == "the decider only plays scenes"


def test_the_deciders_scene_keeps_reflexes_off_the_expression():
    d, body, clock = make()
    assert d.decide(Situation("happy", 1, "happy", 2, "x", clock()), faces=[face(emotion="happy")])["outcome"] == "played"
    assert body.request("reflex", "scene", {"name": "ooh"})["reason"] == "the decider's scene is still playing"
    assert body.request("reflex", "look", {"direction": "left"})["ok"] is False  # the scene moves the head
    clock.advance(5)
    assert body.request("reflex", "scene", {"name": "ooh"})["ok"]


def test_reflexes_leave_greetings_and_mirroring_to_a_running_decider():
    d, body, clock = make()
    reflex = Reflex(body, d.cfg, None, clock)
    reflex.scenes_taken = d.takes_reflex_scenes
    p = face(emotion="happy", conf=0.9)
    reflex.on_event({"type": "face_entered", "face": 1}, p, clock())
    reflex.on_event({"type": "emotion_change", "face": 1, "details": {"to": "happy", "confidence": 0.9}}, p, clock())
    assert "scene" not in body.backend.names()
    d.started = False  # Laya stopped: the reflex table is back
    reflex.on_event({"type": "face_entered", "face": 1}, p, clock())
    assert ("scene", "hello", 1, "") in body.backend.calls


def test_someone_leaving_after_a_visit_and_a_long_empty_room():
    d, body, clock = make(**{"decider.alone_after_s": 100})
    d.read([face()], [], clock())
    clock.advance(40)
    sit = d.read([], [{"type": "face_left", "face": 1, "details": {"seen_s": 40}}], clock())
    assert sit.kind == "left" and sit.details["visit_s"] == 40
    clock.advance(120)
    sit = d.read([], [], clock())
    assert sit.kind == "alone" and "Nobody has been in view for 3 minutes" in sit.text  # since the face left, 160 s
    clock.advance(500)
    assert d.read([], [], clock()) is None  # once until someone comes back


def test_operator_scenes_are_logged_with_what_iro_saw(tmp_path):
    from iro.service import Service

    log = tmp_path / "decisions.jsonl"
    cfg = make_cfg(**{"decider.log": str(log), "perception.enabled": False, "bridge.enabled": False})
    svc = Service(cfg, backend=SimBackend(echo=False))
    svc.decider.latest_faces = [face(emotion="sad", for_s=5)]
    assert svc.command("teleop", "scene", {"name": "comfort", "level": 3})["ok"]
    assert svc.command("agent", "scene", {"name": "happy"})["ok"] is False  # only the operator's are logged
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["kind"] == "operator" and rows[0]["scene"] == "comfort"
    assert rows[0]["level"] == 3 and "looks sad for 5 seconds" in rows[0]["state"]


def test_spectrum_and_spread():
    assert spectrum({"happy": 0.9, "sad": 0.06, "fear": 0.04}) == "happy 90%, sad 6%"
    top, ent = spread({"a": 1.0, "b": 0.0})
    assert top == pytest.approx(1.0) and ent < 0.01
    assert spread({"a": 0.5, "b": 0.5})[1] == pytest.approx(1.0)
    assert "on IRO's left" in describe({"side": "left", "distance": "close", "emotion": "neutral"}, "watching", 20)


def test_the_laya_worker_protocol_through_a_stand_in_edgewatch(tmp_path):
    """LayaProcess runs laya_worker.py; a stand-in edgewatch.decision.laya answers."""
    pkg = tmp_path / "src" / "edgewatch" / "decision"
    pkg.mkdir(parents=True)
    (tmp_path / "src" / "edgewatch" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "laya.py").write_text(
        "class LayaModel:\n"
        "    def __init__(self, model_dir, precision='int8', threads=None):\n"
        "        self.name, self.load_s = 'stand-in-' + precision, 0.01\n"
        "    def predict(self, state, questions):\n"
        "        q = questions['q']; opts = list(q['criteria'])\n"
        "        pick = opts[-1] if 'pick last' in state else opts[0]\n"
        "        return {'answers': {'q': {'choice': pick, 'probabilities': {o: float(o == pick) for o in opts},\n"
        "                'confidence': 0.9}}, 'usage': {'input_tokens': 42}}\n"
        "    def close(self): pass\n")
    cfg = make_cfg(**{"decider.enabled": True, "decider.python": sys.executable, "decider.edgewatch_dir": str(tmp_path),
                      "decider.model_dir": str(tmp_path), "decider.load_timeout_s": 20})
    laya = LayaProcess(cfg)
    assert laya.start(), laya.error
    try:
        assert laya.model == "stand-in-int8"
        q = {"type": "choice", "instructions": "x", "criteria": {"hello": "", NOTHING: ""}}
        assert laya.choose("someone", q)[0]["choice"] == "hello"
        assert laya.choose("pick last", q)[0]["choice"] == NOTHING
    finally:
        laya.close()
    bad = LayaProcess(make_cfg(**{"decider.python": sys.executable, "decider.edgewatch_dir": str(tmp_path / "none"),
                                  "decider.load_timeout_s": 20}))
    assert not bad.start() and "edgewatch" in bad.error  # no edgewatch: a clear error, reflexes stay on


def test_replay_benchmark_over_states_files(tmp_path):
    """laya-bench on two saved states files: the same clip read by two models."""
    from iro.laya_bench import render, run

    def states(path, emotion_after_2s, emotions):
        rows = []
        for i in range(60):  # 12 s at 0.2 s
            t = round(i * 0.2, 1)
            emo = "neutral" if t < 2 else emotion_after_2s
            f = {"id": 1, "box": [280, 200, 120, 120], "visible": True, "dominant": emo, "confidence": 0.8,
                 "for_s": round(t - (0 if t < 2 else 2), 1), "negative_for_s": None, "emotions": emotions(emo)}
            ev = [{"type": "face_entered", "t": 0.0, "face": 1}] if t >= 0.2 else []
            rows.append({"t": t, "frames": i + 1, "faces": [f], "events": ev, "frame_size": [640, 480],
                         "classifier": path.stem, "detector": "d"})
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return path

    deep = states(tmp_path / "deepface.jsonl", "sad", lambda e: {e: 0.55, "fear": 0.25, "neutral": 0.2})
    fer = states(tmp_path / "fer.jsonl", "neutral", lambda e: {e: 0.97, "sad": 0.03})
    report = run(make_cfg(), None, "both", [f"deepface={deep}", f"fer={fer}"], 0.2, 1.0, str(tmp_path / "out"),
                 laya=FakeLaya(ms=400))
    d, f = report["results"]["deepface"], report["results"]["fer"]
    assert d["situations"] == {"arrived": 1, "sad": 1} and d["played"] == {"hello": 1, "comfort": 1}
    assert f["situations"] == {"arrived": 1} and f["mean_top_probability"] > d["mean_top_probability"]
    assert d["mean_entropy"] > f["mean_entropy"] and d["laya_ms_p50"] == 400
    md = (tmp_path / "out" / "report.md").read_text()
    assert "| deepface |" in md and "| fer |" in md and md == render(report)
    assert (tmp_path / "out" / "decisions-fer.jsonl").exists()
