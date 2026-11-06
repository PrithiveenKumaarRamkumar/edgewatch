import numpy as np
import pytest

from edgewatch.bench.metrics import aggregate, ece, score_answers
from edgewatch.bench.vlm_bench import direct_prompt, direct_schema, parse_direct
from edgewatch.buffer import FrameBuffer
from edgewatch.camera import Frame
from edgewatch.config import expand_env, parse_override
from edgewatch.decision.evidence import build_state
from edgewatch.decision.state import IncidentManager
from edgewatch.events import Event
from edgewatch.vlm.images import pack_keyframes
from edgewatch.util import encode_jpeg


def test_config(settings, monkeypatch):
    assert parse_override("semantic.vlm=qwen3-vl-2b-q4") == ("semantic.vlm", "qwen3-vl-2b-q4")
    assert parse_override("buffer.fps=12") == ("buffer.fps", 12)
    monkeypatch.delenv("OPENJEV_API_KEY", raising=False)
    assert expand_env("${OPENJEV_API_KEY:-}") is None
    for name in settings.models["vlms"]:
        spec = settings.vlm_spec(name)
        assert spec.get("backend", "llamacpp") in ("llamacpp", "ort", "onnx_genai", "hailo_genai")
    assert settings.vlm_spec(settings.pipeline["semantic"]["vlm"])


def test_registry_covers_the_requested_models(settings):
    fams = {(v.get("family"), v.get("quant")) for v in settings.models["vlms"].values()}
    assert ("LFM2.5-VL", "Q4_0") in fams and ("LFM2.5-VL", "Q8_0") in fams
    assert {"SmolVLM", "Moondream2", "Qwen3-VL", "Qwen2-VL"} <= {f for f, _ in fams}
    backends = {v["backend"] for v in settings.models["vlms"].values() if v.get("family") == "LFM2.5-VL"}
    assert backends == {"llamacpp", "onnx_genai", "ort"}


def _frame(t, i, w=320, h=180):
    img = np.full((h, w, 3), int(t * 10) % 255, np.uint8)
    return Frame(img, t, 0.0, i)


def test_buffer_rate_window_and_offsets():
    b = FrameBuffer(window_s=2.0, fps=10, max_side=160)
    stored = sum(b.offer(_frame(i / 30, i)) for i in range(150))  # 5 s at 30 fps
    assert 45 <= stored <= 52
    t0, t1 = b.span()
    assert t1 - t0 <= 2.0 + 1e-6
    fr = b.at_offsets(t1, [-1.0, 0.0, 0.0])
    assert len(fr) == 2 and fr[0].t < fr[1].t
    assert max(fr[0].size) == 160


def test_pack_keyframes_collage_for_single_image_models():
    jpgs = [encode_jpeg(np.full((180, 320, 3), c, np.uint8)) for c in (10, 120, 240)]
    assert len(pack_keyframes(jpgs, [-2, -1, 0], max_images=3)) == 3
    one = pack_keyframes(jpgs, [-2, -1, 0], max_images=1)
    assert len(one) == 1


def test_evidence_is_timestamped_and_bounded():
    ev = Event("descent", 17.6, 1, {"duration_s": 0.7, "drop_frac": 0.66, "t_start_rel": -0.7, "t_end_rel": 0.0,
                                    "peak_speed_hps": 1.4, "aspect_now": 1.29, "h_frac_now": 0.3})
    s = build_state("home", ev, "word " * 1000, "smolvlm-500m", [-3.0, -1.0, 0.0, 1.0], max_chars=600)
    assert len(s) <= 600 and "0.70s" in s and "-3.0s" in s and s.endswith("...")


def test_incident_lifecycle():
    changes = []
    m = IncidentManager({"open_threshold": 0.6, "close_threshold": 0.25, "escalate_after_s": 60},
                        on_change=lambda inc, why: changes.append(inc.status))
    fall = Event("descent", 10.0, 1)
    m.on_event(fall)
    assert m.current.status == "suspected"
    m.on_decision(fall, {"p_fell": 0.9, "p_on_floor": 0.9}, 13.0)
    assert m.current.status == "confirmed"
    m.tick(71.0)
    assert m.current.status == "escalated"
    m.on_event(Event("rose_up", 80.0, 1))
    inc = m.current
    m.on_decision(Event("recheck", 82.0, 1), {"p_fell": 0.8, "p_on_floor": 0.1}, 82.0)
    assert inc.status == "resolved" and inc.resolution == "recovered" and m.current is None
    assert changes == ["suspected", "confirmed", "escalated", "resolved"]


def test_false_alarm_closes_a_suspected_incident():
    m = IncidentManager({})
    sit = Event("descent", 5.0, 1)
    m.on_event(sit)
    m.on_decision(sit, {"p_fell": 0.05, "p_needs_help": 0.02, "p_on_floor": 0.9}, 8.0)
    assert m.incidents[0].resolution == "false_alarm"


def test_a_late_decision_does_not_close_a_newer_descent():
    from edgewatch.decision.state import IncidentManager

    # the demo's opening: the operator's close-up opens #1; the fall happens while its check still runs
    m = IncidentManager({})
    closeup, fall = Event("low_posture", 3.2, 1), Event("descent", 17.3, 1, {"peak_speed_hps": 0.9})
    m.on_event(closeup)
    m.on_event(fall)
    m.on_decision(closeup, {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 0.0}, 19.6)
    assert m.incidents[0].resolution == "false_alarm"
    assert m.current is m.incidents[1] and m.current.trigger.t == 17.3 and m.current.status == "suspected"
    m.on_decision(fall, {"p_fell": 1.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 25.0)
    assert m.incidents[1].status == "confirmed"

    # run 3: the sit-down happened before the recovery decision arrived; it gets its own incident
    m = IncidentManager({})
    fall, rose, sit = Event("descent", 18.9, 1), Event("rose_up", 43.9, 1), Event("descent", 60.5, 1)
    m.on_event(fall)
    m.on_decision(fall, {"p_fell": 1.0, "p_needs_help": 1.0, "p_on_floor": 1.0}, 35.0)
    m.on_event(rose)
    m.on_event(sit)
    m.on_decision(rose, {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 0.0}, 65.0)
    assert m.incidents[0].resolution == "recovered" and m.current.trigger.t == 60.5
    m.on_decision(sit, {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 66.0)
    assert m.incidents[1].resolution == "false_alarm" and m.current is None

    # final live run: a recheck of the fall's incident, slow on battery, must not confirm the sit-down's
    m = IncidentManager({})
    fall, recheck, sit = Event("descent", 17.4, 1), Event("recheck", 49.1, 1), Event("descent", 60.9, 1)
    m.on_event(fall)
    m.on_decision(fall, {"p_fell": 1.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 37.1)
    m.on_event(Event("rose_up", 44.6, 1))
    m.on_event(sit)
    m.on_decision(Event("rose_up", 44.6, 1), {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 0.0}, 73.9)
    assert m.current.trigger.t == 60.9 and m.current.status == "suspected"
    m.on_decision(recheck, {"p_fell": 0.0, "p_needs_help": 1.0, "p_on_floor": 0.0}, 99.2)
    assert m.current.status == "suspected" and m.current.decisions[-1]["stale"]
    m.on_decision(sit, {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 120.1)
    assert m.incidents[-1].resolution == "false_alarm" and m.current is None

    # with nothing open, a late "fell" about a moment before the person got up opens nothing ...
    m = IncidentManager({})
    fall, low = Event("descent", 17.4, 1), Event("low_posture", 19.5, 1)
    m.on_event(fall)
    m.on_event(low)
    m.on_decision(fall, {"p_fell": 1.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 37.1)
    m.on_event(Event("rose_up", 44.6, 1))
    m.on_decision(Event("rose_up", 44.6, 1), {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 0.0}, 60.0)
    assert m.on_decision(low, {"p_fell": 1.0, "p_needs_help": 1.0, "p_on_floor": 1.0}, 70.0) is None
    assert len(m.incidents) == 1
    # ... but a fall after that still does
    assert m.on_decision(Event("low_posture", 80.0, 1), {"p_fell": 1.0, "p_on_floor": 1.0}, 90.0).status == "confirmed"

    # a later low posture is the same episode: no second incident
    m = IncidentManager({})
    sit, low = Event("descent", 5.0, 1), Event("low_posture", 7.0, 1)
    m.on_event(sit)
    m.on_event(low)
    m.on_decision(sit, {"p_fell": 0.0, "p_needs_help": 0.0, "p_on_floor": 1.0}, 9.0)
    assert len(m.incidents) == 1 and m.current is None


def test_scoring_and_calibration(settings):
    q = settings.questions["questions"]
    labels = {"fell": True, "posture": "lying", "concern": 3}
    answers = {"fell": {"type": "noul", "prediction": True, "p_yes": 0.8},
               "posture": {"type": "choice", "prediction": "sitting", "probabilities": {"sitting": 0.6, "lying": 0.4}},
               "concern": {"type": "score", "prediction": 2, "probabilities": {"2": 0.5, "3": 0.5}}}
    rows = score_answers(labels, answers, q)
    by = {r["qid"]: r for r in rows}
    assert by["fell"]["correct"] and by["fell"]["brier"] == pytest.approx(0.04)
    assert not by["posture"]["correct"] and by["posture"]["p_truth"] == pytest.approx(0.4)
    assert by["concern"]["abs_err"] in (0, 1)
    agg = aggregate(rows)
    assert agg["fell"]["accuracy"] == 1.0 and "_all" in agg
    # a labelled question without an answer is a miss, not a skipped row
    miss = aggregate(score_answers({"fell": True, "posture": "lying"}, {"fell": answers["fell"]}, q))
    assert miss["posture"]["accuracy"] == 0.0 and miss["posture"]["missing"] == 1 and miss["fell"]["missing"] == 0
    assert ece([0.9, 0.9, 0.1], [True, True, False]) == pytest.approx(0.1, abs=1e-9)


def test_direct_answers(settings):
    q = settings.questions["questions"]
    schema = direct_schema(q)
    assert schema["properties"]["posture"]["enum"][0] == "standing" and set(schema["required"]) == set(q)
    assert '"concern" (integer 0-3)' in direct_prompt(q, "Frames.")
    ans, ok = parse_direct('Sure: {"fell": "yes", "posture": "Lying", "concern": 2.6, "bogus": 1}', q)
    assert ok and ans["fell"]["prediction"] is True and ans["posture"]["prediction"] == "lying"
    assert ans["concern"]["prediction"] == 3
    assert parse_direct("no json here", q) == ({}, False)
