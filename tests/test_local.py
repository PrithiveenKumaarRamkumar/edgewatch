"""local-cpu branch: LFM2-VL preprocessing port, ORT generation loop, dashboard API, local config."""
import io
import json
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from edgewatch.config import Settings
from edgewatch.vlm.lfm2vl import (IMAGE_TOKEN, Lfm2VlImageProcessor, OrtLfm2VL, build_prompt, expand_images)

ROOT = Path(__file__).resolve().parents[1]
CFG = {"downsample_factor": 2, "encoder_patch_size": 16, "max_image_tokens": 256, "min_image_tokens": 64,
       "tile_size": 512, "max_tiles": 10, "min_tiles": 2, "use_thumbnail": True, "do_image_splitting": True,
       "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "max_pixels_tolerance": 2.0}


def _img(w, h):
    from PIL import Image

    return Image.fromarray((np.arange(h * w * 3) % 251).astype(np.uint8).reshape(h, w, 3))


def test_smart_resize_matches_the_vision_encoder():
    p = Lfm2VlImageProcessor(CFG)
    # the demo's 720x406 camera crop: 252 tokens, which the real LFM2.5-VL-450M encoder returned
    assert p.smart_resize(406, 720) == (672, 384)
    assert p.tokens_for_image(384, 672) == 252
    assert p.smart_resize(216, 384) == (384, 224) and p.tokens_for_image(224, 384) == 84
    assert p.max_num_patches == 1024 and p.tokens_per_tile() == 256


def test_large_images_are_tiled_with_a_thumbnail():
    p = Lfm2VlImageProcessor(CFG)
    info = p(_img(2048, 1024))
    # 2x1 and 4x2 match the 2:1 aspect equally; transformers' tie-break prefers 4x2 (area > half the grid's)
    assert (info["rows"], info["cols"]) == (2, 4) and info["pixel_values"].shape == (9, 1024, 768)
    assert info["size"] == (352, 704)
    ph = p.placeholder(info)
    assert ph.startswith("<|image_start|><|img_row_1_col_1|>") and "<|img_row_2_col_4|>" in ph and "<|img_thumbnail|>" in ph
    assert ph.count(IMAGE_TOKEN) == p.expected_tokens(info) == 8 * 256 + 242
    assert info["pixel_attention_mask"][8].sum() == (352 // 16) * (704 // 16)
    small = p(_img(900, 500))  # 896x512 after rounding: under the 2x-of-256-tokens limit, so one image
    assert (small["rows"], small["cols"]) == (1, 1)


def test_patch_layout_is_y_x_channel():
    from PIL import Image

    p = Lfm2VlImageProcessor(CFG)
    arr = np.random.default_rng(0).integers(0, 255, (384, 672, 3), dtype=np.uint8)
    info = p(Image.fromarray(arr))  # already at the smart-resized size, so no resampling
    expect = ((arr[:16, 16:32].astype(np.float32) / 255 - 0.5) / 0.5).reshape(-1)
    assert np.allclose(info["pixel_values"][0, 1], expect, atol=1e-6)
    assert tuple(info["spatial_shapes"][0]) == (24, 42) and info["pixel_attention_mask"][0].sum() == 1008


def test_prompt_matches_the_chat_template():
    s = build_prompt("Describe.", 2, system="Be brief.")
    assert s == ("<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n<image><image>Describe."
                 "<|im_end|>\n<|im_start|>assistant\n")
    out = expand_images(s, ["[A<image>]", "[B]"])
    assert "[A<image>][B]Describe." in out
    with pytest.raises(ValueError):
        expand_images(s, ["only one"])


class _IO:
    def __init__(self, name, shape=None, type_="tensor(float)"):
        self.name, self.shape, self.type = name, shape or [], type_


class _Tok:
    """Tiny tokenizer: every character is a token; <image> and the specials are single tokens."""
    SPECIAL = ["<image>", "<|im_end|>", "<|startoftext|>", "<|im_start|>", "<|image_start|>", "<|image_end|>"]

    def token_to_id(self, t):
        return 1000 + self.SPECIAL.index(t) if t in self.SPECIAL else None

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for j, sp in enumerate(self.SPECIAL):
                if text.startswith(sp, i):
                    ids.append(1000 + j)
                    i += len(sp)
                    break
            else:
                ids.append(ord(text[i]) % 900)
                i += 1
        return type("E", (), {"ids": ids})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (i % 26)) for i in ids if i < 1000)


def _fake_model(script):
    m = OrtLfm2VL.__new__(OrtLfm2VL)
    m.name, m.proc, m.tok, m.bos, m.pad = "fake", Lfm2VlImageProcessor(CFG), _Tok(), "<|startoftext|>", "tight"
    m.image_token_id, m.eos_ids = 1000, {1001}
    calls = []

    class Vision:
        def run(self, _, feed):
            n = int(feed["pixel_attention_mask"].sum() // 4)
            return [np.ones((n, 8), np.float32)]

    class Embed:
        def run(self, _, feed):
            return [np.zeros((1, feed["input_ids"].shape[1], 8), np.float32)]

    class Decoder:
        def run(self, _, feed):
            calls.append({k: v.shape for k, v in feed.items()})
            logits = np.zeros((1, 1, 1100), np.float32)
            logits[0, -1, script[len(calls) - 1]] = 1.0
            past = feed["past_key_values.0.key"]
            n = feed["inputs_embeds"].shape[1]
            return [logits, np.zeros((1, 4, 3)), np.zeros((1, 2, past.shape[2] + n, 4))]

    m.vision, m.embed, m.decoder = Vision(), Embed(), Decoder()
    m.vis_inputs = {"pixel_values", "pixel_attention_mask", "spatial_shapes"}
    m.embed_input = "input_ids"
    m.dec_inputs = {"inputs_embeds": _IO("inputs_embeds"), "attention_mask": _IO("attention_mask", type_="tensor(int64)"),
                    "past_conv.0": _IO("past_conv.0", ["batch_size", 4, 3]),
                    "past_key_values.0.key": _IO("past_key_values.0.key", ["batch_size", 2, "past_sequence_length", 4])}
    m.dec_outputs = ["logits", "present_conv.0", "present.0.key"]
    m.embeds_dtype = np.float32
    return m, calls


def test_generation_loop_feeds_caches_and_stops_at_eos():
    from edgewatch.util import encode_jpeg

    m, calls = _fake_model([5, 6, 1001])
    jpg = encode_jpeg(np.zeros((216, 384, 3), np.uint8))
    r = m.chat([jpg], "hi", max_tokens=10)
    assert r.error is None and r.completion_tokens == 2 and r.text == "fg"
    assert r.stages["image_tokens"] == 84
    first, second, third = calls
    assert first["past_key_values.0.key"][2] == 0 and second["past_key_values.0.key"][2] == first["inputs_embeds"][1]
    assert second["inputs_embeds"][1] == 1 and third["attention_mask"][1] == first["attention_mask"][1] + 2


def test_generation_can_be_preempted(fake_llama):
    from edgewatch.util import encode_jpeg
    from edgewatch.vlm.llamacpp import OpenAIStyleVLM

    m, calls = _fake_model([5, 6, 7, 8, 1001])
    steps = iter([False, False, True])
    r = m.chat([encode_jpeg(np.zeros((216, 384, 3), np.uint8))], "hi", max_tokens=10, should_stop=lambda: next(steps))
    assert r.stages["preempted"] and r.completion_tokens == 2 and len(calls) == 2
    r2 = OpenAIStyleVLM(fake_llama.url, "m", stream=True).chat([], "q", should_stop=lambda: True)
    assert r2.stages["preempted"] and r2.text == ""


def test_preemption_cuts_a_running_onnx_pass():
    """should_stop reaches into a long vision pass through RunOptions.terminate, not only between steps."""
    from edgewatch.util import encode_jpeg

    m, calls = _fake_model([5, 1001])

    class RunOptions:
        terminate = False

    class SlowVision:
        def run(self, _, feed, ro=None):
            t0 = time.time()
            while not ro.terminate:  # like ORT: the pass ends with an error once terminate is set
                if time.time() - t0 > 5:
                    return [np.ones((int(feed["pixel_attention_mask"].sum() // 4), 8), np.float32)]
                time.sleep(0.005)
            raise RuntimeError("Exiting due to terminate flag being set to true.")

    m._ort = type("FakeOrt", (), {"RunOptions": RunOptions})
    m.vision = SlowVision()
    stop_at = time.time() + 0.1
    t0 = time.time()
    r = m.chat([encode_jpeg(np.zeros((216, 384, 3), np.uint8))], "hi", should_stop=lambda: time.time() >= stop_at)
    assert r.stages["preempted"] and r.error is None and not calls and time.time() - t0 < 1.0


def test_moving_down_fires_early_in_a_descent():
    from edgewatch.events import EventDetector, _TrackState

    det = EventDetector({})
    tr = type("T", (), {"id": 1, "label": "person"})()
    det._state[1] = _TrackState(standing_h=200.0)
    tr.history = [(0.0, (0, 100, 50, 300)), (0.2, (0, 104, 50, 300)), (0.4, (0, 110, 50, 300))]
    tr.box = tr.history[-1][1]
    assert not det.moving_down([tr], 0.4)          # 10 px of 200: swaying, bending a little
    tr.history.append((0.6, (0, 135, 55, 300)))
    tr.box = tr.history[-1][1]
    assert det.moving_down([tr], 0.6)              # 35 px within 0.6 s: 17% of standing height


def test_tight_padding_keeps_the_layout():
    p = Lfm2VlImageProcessor(CFG)
    full, tight = p(_img(384, 216)), p(_img(384, 216), pad="tight")
    assert full["pixel_values"].shape == (1, 1024, 768) and tight["pixel_values"].shape == (1, 336, 768)
    assert np.array_equal(full["pixel_values"][:, :336], tight["pixel_values"])
    assert p.placeholder(full) == p.placeholder(tight)


def test_compact_direct_prompt_round_trips():
    from edgewatch.bench.vlm_bench import direct_prompt, direct_prompt_compact, direct_schema, parse_direct
    from edgewatch.semantic import _json_field

    q = Settings.load("configs/local.yaml", root=ROOT).questions["questions"]
    compact = direct_prompt_compact(q, "Frames at -1.5s, 0.0s.", with_description=True)
    assert len(compact) < 0.6 * len(direct_prompt(q, "Frames at -1.5s, 0.0s.", with_description=True))
    assert all(f'"{qid}"' in compact for qid in q) and '"description"' in compact
    reply = ('{"description": "A man lies on the kitchen floor", "person_present": true, "on_floor": true, '
             '"fell": true, "needs_help": "yes", "posture": "lying down", "descent": "uncontrolled", "concern": 3}')
    answers, ok = parse_direct(reply, q)
    assert ok and set(answers) == set(q)
    assert answers["posture"]["prediction"] == "lying" and answers["needs_help"]["p_yes"] == 1.0
    assert answers["concern"]["prediction"] == 3
    assert _json_field(reply, "description") == "A man lies on the kitchen floor"
    assert _json_field('{"description": "A man lies', "description") == "A man lies"  # cut off mid-answer
    assert "description" in direct_schema(q, True)["required"] and "description" not in direct_schema(q)["properties"]


def test_fallback_takes_the_fall_from_the_tracker_speed():
    from edgewatch.semantic import apply_motion, summarize_direct

    def vlm(posture, floor, fell=False):  # what LFM2.5-VL-450M answers: "fell" is the same for everything
        return {"posture": {"type": "choice", "prediction": posture, "probabilities": {posture: 1.0}},
                "on_floor": {"type": "noul", "prediction": floor, "p_yes": float(floor)},
                "fell": {"type": "noul", "prediction": fell, "p_yes": float(fell)}}

    fall = {"peak_speed_hps": 1.04, "duration_s": 2.07}       # run 3: a 0.70 s fall timed late under load
    sit = {"peak_speed_hps": 0.77, "duration_s": 1.23}
    a, m = apply_motion(vlm("lying", True), fall)
    assert summarize_direct(a)["p_fell"] == 1.0 and a["descent"]["prediction"] == "uncontrolled" and m["fast"]
    a, m = apply_motion(vlm("sitting", True, fell=True), sit)
    assert summarize_direct(a)["p_fell"] == 0.0 and a["descent"]["prediction"] == "controlled" and not m["fast"]
    a, _ = apply_motion(vlm("standing", False), fall)          # got back up: no longer a fall now
    assert summarize_direct(a)["p_fell"] == 0.0
    a, _ = apply_motion(vlm("none", False), fall)              # dropped out of view fast
    assert summarize_direct(a)["p_fell"] == 1.0
    lost = {"peak_speed_hps": 0.72, "duration_s": 1.33, "lost_during_descent": True}  # slow detector, lost
    a, m = apply_motion(vlm("lying", True), lost)
    assert summarize_direct(a)["p_fell"] == 1.0 and m["lost"] and not m["fast"]
    a, _ = apply_motion(vlm("standing", False), lost)
    assert summarize_direct(a)["p_fell"] == 0.0
    same, m = apply_motion(vlm("lying", True), None)           # no descent measured: the VLM's answer stands
    assert m is None and same["fell"]["prediction"] is False and "by" not in same["fell"]
    assert apply_motion({}, fall) == ({}, None)                # unparseable reply: nothing to combine
    # the tracker's numbers are numpy; the record must come out as JSON true/false, not "False"
    import json

    from edgewatch.util import _json_default

    _, m = apply_motion(vlm("sitting", True), {"peak_speed_hps": np.float64(0.68), "duration_s": np.float64(1.67)})
    assert json.loads(json.dumps(m, default=_json_default))["fast"] is False
    assert json.loads(json.dumps({"x": np.bool_(False)}, default=_json_default))["x"] is False


def test_description_from_the_answers_when_the_model_leaves_it_out():
    from edgewatch.bench.vlm_bench import parse_direct
    from edgewatch.semantic import describe_answers

    q = Settings.load("configs/local.yaml", root=ROOT).questions["questions"]
    # a real reply from the live run: the description field, listed last in the prompt, is missing
    reply = ('```json\n{\n  "person_present": true,\n  "on_floor": true,\n  "fell": false,\n  '
             '"needs_help": false,\n  "posture": "lying down",\n  "descent": "none",\n  "concern": 1\n}\n```')
    answers, ok = parse_direct(reply, q)
    assert ok and describe_answers(answers) == "Person lying down, on the floor."
    assert describe_answers(parse_direct('{"person_present": false, "posture": "none"}', q)[0]) == "No person visible."
    assert describe_answers({}) is None


def test_recheck_of_a_closed_incident_is_dropped():
    from edgewatch.events import Event
    from edgewatch.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p._cv, p._pinned = threading.Condition(), {}
    p.incidents = type("I", (), {"current": None})()
    ev = Event("recheck", 49.1, 1, {"incident": 2})
    p._pinned[id(ev)] = ["frames"]
    assert p._run_job(ev) == {} and not p._pinned        # no incident open: no VLM call
    p.incidents.current = type("Inc", (), {"id": 3, "status": "confirmed"})()
    p._pinned[id(ev)] = ["frames"]
    assert p._run_job(ev) == {} and not p._pinned        # a different incident is open now
    low = Event("low_posture", 50.0, 1, {})
    p._pinned[id(low)] = ["frames"]
    assert p._run_job(low) == {} and not p._pinned       # already confirmed: no second opinion needed


def test_pipeline_keeps_the_descent_for_the_open_incident():
    from edgewatch.events import Event
    from edgewatch.pipeline import Pipeline

    p = Pipeline.__new__(Pipeline)
    p._last_descent, p.motion_max_age_s = None, 30.0
    p.incidents = type("I", (), {"current": None})()
    d = Event("descent", 10.0, 1, {"peak_speed_hps": 1.5})
    want = {**d.details, "t_event": 10.0}                               # with its time, for "earlier, at -2.0s"
    assert p._motion_for(d) == want
    p._last_descent = d
    assert p._motion_for(Event("low_posture", 12.0, 1, {})) == want
    assert p._motion_for(Event("low_posture", 50.0, 1, {})) is None   # too old, no incident open
    p.incidents.current = object()
    assert p._motion_for(Event("recheck", 50.0, 1, {})) == want        # still the incident's descent


def test_shared_vlm_handle_is_not_closed_by_the_engine():
    from edgewatch.semantic import SemanticEngine
    from edgewatch.vlm import VLMHandle

    class Client:
        closed = False

        def close(self):
            Client.closed = True

    s = Settings.load("configs/local.yaml", root=ROOT)
    s.pipeline["openjev"]["enabled"] = False
    s.pipeline["laya"]["enabled"] = False  # no decision model: the VLM-direct fallback
    h = VLMHandle(Client(), None, {"name": "shared", "max_images": 3}, 1.0)
    eng = SemanticEngine(s, handle=h)
    assert eng.vlm_name == "shared" and eng.decision_source == "vlm-direct"
    eng.close()
    assert not Client.closed


class _FakePipeline:
    def __init__(self):
        from edgewatch.util import encode_jpeg

        self.jpeg = encode_jpeg(np.full((90, 160, 3), 128, np.uint8))
        self.incidents = type("I", (), {"incidents": []})()

    def state(self):
        return {"now_wall": time.time(), "t": 1.0, "frames": 30, "analysis": None}

    def status(self):
        return {"t": 1.0}

    def wait_frame(self, last, timeout=1.0):
        return self.jpeg, last + 1

    def ask(self, q, offsets, decide=False):
        return {"question": q, "answer": "a person is standing", "vlm": {"model": "fake"}}


def test_dashboard_endpoints():
    from edgewatch.api import serve

    srv = serve(_FakePipeline(), "127.0.0.1", 0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert "EDGEWATCH" in html and "/stream.mjpg" in html and "EventSource" in html
        assert json.loads(urllib.request.urlopen(base + "/state", timeout=5).read())["frames"] == 30
        with urllib.request.urlopen(base + "/events", timeout=5) as r:
            assert r.headers["Content-Type"].startswith("text/event-stream")
            assert json.loads(r.readline().decode().removeprefix("data: "))["t"] == 1.0
        with urllib.request.urlopen(base + "/stream.mjpg", timeout=5) as r:
            assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
            head = r.read(200)
            assert b"--frame" in head and b"\xff\xd8" in head
        req = urllib.request.Request(base + "/ask", data=json.dumps({"question": "what?"}).encode(),
                                     headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req, timeout=5).read())["answer"] == "a person is standing"
    finally:
        srv.shutdown()


def test_local_config_inherits_and_demo_crop(tmp_path):
    s = Settings.load("configs/local.yaml", root=ROOT)
    assert s.pipeline["detector"]["backend"] == "ort" and s.pipeline["semantic"]["vlm"] == "lfm25-vl-450m-ort-q4-vq8"
    assert s.pipeline["buffer"]["window_s"] == 20  # from pipeline.yaml
    assert s.vlm_spec("lfm25-vl-450m-ort-q4")["backend"] == "ort"
    clip = ROOT / "data" / "demo" / "clips" / "sit.mp4"
    if clip.exists():
        from edgewatch.camera import OpenCVSource

        src = OpenCVSource(str(clip), realtime=False, crop=[10, 20, 310, 220])
        f = src.read()
        src.close()
        assert f.image.shape == (200, 300, 3)


def test_windows_runtime_helper():
    from edgewatch import winrt

    loaded = winrt.ensure_msvc_runtime(ROOT / "models" / "runtime")
    assert isinstance(loaded, list)
    try:
        ort = winrt.import_onnxruntime()
    except ImportError:
        pytest.skip("onnxruntime not installed")
    assert "CPUExecutionProvider" in ort.get_available_providers()
