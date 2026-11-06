import pytest

from edgewatch.decision.openjev import OpenJevClient, OpenJevError, parse_server_timing, validate_questions
from edgewatch.vlm.llamacpp import OpenAIStyleVLM

QUESTIONS = {
    "fell": {"type": "noul", "instructions": "A person fell down unintentionally"},
    "posture": {"type": "choice", "instructions": "Posture?", "criteria": {"standing": "up", "lying": "down"}},
    "concern": {"type": "score", "instructions": "How bad?", "criteria": ["none", "some", "high"]},
}


def test_openjev_roundtrip(fake_openjev):
    c = OpenJevClient(fake_openjev.url, "jev-latest")
    assert c.health() and c.models() == ["verdict-1.4"]
    d = c.decide("A man is lying on the floor.", QUESTIONS, images=[b"x"])
    assert d.model == "verdict-1.4" and d.input_tokens == 123
    assert d.p("fell") == pytest.approx(0.9)
    assert d.answers["posture"].prediction == "lying"
    assert d.answers["concern"].prediction in (0, 1, 2)
    assert d.server_model_ms == pytest.approx(41.2)
    assert "images" not in fake_openjev.calls[-1]  # send_images defaults to off (text-only backends)


def test_openjev_images_and_errors(fake_openjev):
    c = OpenJevClient(fake_openjev.url, "jev-latest", send_images=True)
    c.decide("x", QUESTIONS, images=[b"\xff\xd8jpeg"])
    assert fake_openjev.calls[-1]["images"][0].startswith("data:image/jpeg;base64,")
    with pytest.raises(OpenJevError, match="Unknown model"):
        OpenJevClient(fake_openjev.url, "nope").decide("x", QUESTIONS)


def test_question_validation():
    validate_questions(QUESTIONS, max_choices=24)
    with pytest.raises(ValueError):
        validate_questions({"x": {"type": "choice", "criteria": {}}})
    with pytest.raises(ValueError):
        validate_questions({"x": {"type": "score", "criteria": list(range(11))}})
    assert parse_server_timing("model;dur=41.2, server;dur=2.8, total;dur=44.0") == {"model": 41.2, "server": 2.8, "total": 44.0}


@pytest.mark.parametrize("stream", [True, False])
def test_llama_client(fake_llama, stream):
    vlm = OpenAIStyleVLM(fake_llama.url, "smolvlm-256m", stream=stream, cache_prompt=False)
    r = vlm.chat([b"\xff\xd8a", b"\xff\xd8b"], "Describe.", max_tokens=32)
    assert r.error is None and r.text == "A person lies on the floor."
    assert r.prompt_tokens == 812 and r.gen_tok_s == 10.0 and r.n_images == 2
    assert r.ttft_ms is not None
    body = fake_llama.calls[-1]
    assert body["cache_prompt"] is False
    parts = body["messages"][-1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]


def test_llama_json_schema(fake_llama):
    vlm = OpenAIStyleVLM(fake_llama.url, "m", stream=False)
    vlm.chat([], "q", json_schema={"type": "object"})
    assert fake_llama.calls[-1]["response_format"]["type"] == "json_schema"
    OpenAIStyleVLM(fake_llama.url, "m", stream=False, json_mode="prompt").chat([], "q", json_schema={"type": "object"})
    assert "response_format" not in fake_llama.calls[-1]


def test_semantic_engine_detector_only(settings, fake_openjev):
    import numpy as np

    from edgewatch.buffer import FrameBuffer
    from edgewatch.camera import Frame
    from edgewatch.events import Event
    from edgewatch.semantic import SemanticEngine

    settings.pipeline["openjev"]["base_url"] = fake_openjev.url
    eng = SemanticEngine(settings, vlm_name="none")
    buf = FrameBuffer(window_s=5, fps=10, max_side=160)
    for i in range(40):
        buf.offer(Frame(np.zeros((90, 160, 3), np.uint8), i / 10, 0.0, i))
    ev = Event("descent", 3.0, 1, {"duration_s": 0.7, "drop_frac": 0.66, "t_start_rel": -0.7, "aspect_now": 1.3,
                                   "h_frac_now": 0.3, "peak_speed_hps": 1.2})
    res = eng.analyze(ev, buf.at_offsets(ev.t, [-1.0, 0.0]), context="Person is on the floor.")
    assert res["vlm"]["model"] == "none" and res["decision"]["model"] == "verdict-1.4"
    assert res["summary"]["p_fell"] == pytest.approx(0.9)
    assert "0.70s" in fake_openjev.calls[-1]["state"] and "Vision model" not in fake_openjev.calls[-1]["state"]
    with pytest.raises(RuntimeError):
        eng.ask("hi", [], 0.0)
    eng.close()


def test_llama_unreachable_is_an_error_result():
    r = OpenAIStyleVLM("http://127.0.0.1:9", "m", stream=False, timeout_s=2).chat([], "q")
    assert r.error and r.text == ""
