"""Laya on ONNX Runtime without PyTorch: the converter against an independent NumPy forward pass on a
tiny random checkpoint, the prompt builder and decoder against laya 0.3.4's documented behaviour,
and the decider end to end. The real checkpoint is checked by `python -m edgewatch laya check`
(skipped here unless it is installed)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from edgewatch.decision import laya
from edgewatch.decision.laya_onnx import SafeTensors, _onnx, build_model

ROOT = Path(__file__).resolve().parents[1]

ENC = {"hidden_size": 128, "num_attention_heads": 4, "num_hidden_layers": 4, "intermediate_size": 96,
       "local_attention": 8, "norm_eps": 1e-5, "vocab_size": 40,
       "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "full_attention"],
       "rope_parameters": {"full_attention": {"rope_theta": 160000.0}, "sliding_attention": {"rope_theta": 10000.0}}}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = np.ascontiguousarray(v).tobytes()
        header[k] = {"dtype": {np.float16: "F16", np.float32: "F32"}[v.dtype.type], "shape": list(v.shape),
                     "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((-len(h)) % 8)
    path.write_bytes(len(h).to_bytes(8, "little") + h + b"".join(blobs))


def random_checkpoint(rng: np.random.Generator) -> dict[str, np.ndarray]:
    d, inter, v = ENC["hidden_size"], ENC["intermediate_size"], ENC["vocab_size"]
    f16 = lambda *shape, s=0.08: (rng.standard_normal(shape) * s).astype(np.float16)  # noqa: E731
    ln = lambda: (1 + rng.standard_normal(d) * 0.1).astype(np.float16)  # noqa: E731
    w = {"encoder.embeddings.tok_embeddings.weight": f16(v, d, s=0.5), "encoder.embeddings.norm.weight": ln(),
         "encoder.final_norm.weight": ln(), "type_emb.weight": f16(3, d, s=0.3)}
    for i in range(ENC["num_hidden_layers"]):
        p = f"encoder.layers.{i}."
        if i:
            w[p + "attn_norm.weight"] = ln()
        w[p + "attn.Wqkv.weight"] = f16(3 * d, d)
        w[p + "attn.Wo.weight"] = f16(d, d)
        w[p + "mlp_norm.weight"] = ln()
        w[p + "mlp.Wi.weight"] = f16(2 * inter, d)
        w[p + "mlp.Wo.weight"] = f16(d, inter)
    for j in range(2):
        p = f"head.layers.{j}."
        w.update({p + "self_attn.in_proj_weight": f16(3 * d, d), p + "self_attn.in_proj_bias": f16(3 * d, s=0.02),
                  p + "self_attn.out_proj.weight": f16(d, d), p + "self_attn.out_proj.bias": f16(d, s=0.02),
                  p + "linear1.weight": f16(4 * d, d), p + "linear1.bias": f16(4 * d, s=0.02),
                  p + "linear2.weight": f16(d, 4 * d), p + "linear2.bias": f16(d, s=0.02),
                  p + "norm1.weight": ln(), p + "norm1.bias": f16(d, s=0.02),
                  p + "norm2.weight": ln(), p + "norm2.bias": f16(d, s=0.02)})
    w.update({"scorer.0.weight": ln(), "scorer.0.bias": f16(d, s=0.02), "scorer.1.weight": f16(d, d),
              "scorer.1.bias": f16(d, s=0.02), "scorer.3.weight": f16(1, d, s=0.3), "scorer.3.bias": f16(1, s=0.02),
              "act_head.0.weight": f16(256, d + 4), "act_head.0.bias": f16(256, s=0.02),
              "act_head.2.weight": f16(2, 256), "act_head.2.bias": f16(2, s=0.02),
              "temperature": np.ones(3, np.float32)})
    return w


# ---------------------------------------------------------------- independent reference (plain NumPy)

def _ln(x, g, b=None, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps) * g
    return y + b if b is not None else y


def _gelu(x):
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _mha(x, wq, wk, wv, bq, bk, bv, wo, bo, n_heads, allowed, rope=None):
    b, s, d = x.shape
    hd = d // n_heads
    split = lambda t: t.reshape(b, s, n_heads, hd).transpose(0, 2, 1, 3)  # noqa: E731
    q, k, v = split(x @ wq.T + bq), split(x @ wk.T + bk), split(x @ wv.T + bv)
    if rope is not None:
        cos, sin = rope
        rot = lambda t: np.concatenate([-t[..., hd // 2:], t[..., :hd // 2]], -1)  # noqa: E731
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
    sc = np.where(allowed, q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd), -1e30)
    o = (_softmax(sc) @ v).transpose(0, 2, 1, 3).reshape(b, s, d)
    return o @ wo.T + bo


def reference(w, ids, att, mpos, mmask, qtype):
    w = {k: v.astype(np.float64) for k, v in w.items()}
    d, nh = ENC["hidden_size"], ENC["num_attention_heads"]
    hd, b, s = d // nh, *ids.shape
    zero = np.zeros(d)
    x = _ln(w["encoder.embeddings.tok_embeddings.weight"][ids], w["encoder.embeddings.norm.weight"])
    keys = att.astype(bool)[:, None, None, :]
    pos = np.arange(s, dtype=np.float64)
    near = np.abs(pos[:, None] - pos[None, :]) <= ENC["local_attention"] // 2
    for i, kind in enumerate(ENC["layer_types"]):
        p = f"encoder.layers.{i}."
        theta = ENC["rope_parameters"][kind]["rope_theta"]
        inv = 1.0 / theta ** (np.arange(0, hd, 2) / hd)
        fr = pos[:, None] * inv[None, :]
        emb = np.concatenate([fr, fr], -1)
        y = x if i == 0 else _ln(x, w[p + "attn_norm.weight"])
        wq, wk, wv = np.split(w[p + "attn.Wqkv.weight"], 3, 0)
        allowed = keys & (near if kind == "sliding_attention" else True)
        x = x + _mha(y, wq, wk, wv, zero, zero, zero, w[p + "attn.Wo.weight"], zero, nh, allowed,
                     (np.cos(emb), np.sin(emb)))
        m = _ln(x, w[p + "mlp_norm.weight"]) @ w[p + "mlp.Wi.weight"].T
        inp, gate = np.split(m, 2, -1)
        x = x + (_gelu(inp) * gate) @ w[p + "mlp.Wo.weight"].T
    x = _ln(x, w["encoder.final_norm.weight"]) + w["type_emb.weight"][qtype][:, None, :]
    for j in range(2):  # nn.TransformerEncoderLayer(norm_first=True, activation=relu)
        p = f"head.layers.{j}."
        wq, wk, wv = np.split(w[p + "self_attn.in_proj_weight"], 3, 0)
        bq, bk, bv = np.split(w[p + "self_attn.in_proj_bias"], 3)
        y = _ln(x, w[p + "norm1.weight"], w[p + "norm1.bias"])
        x = x + _mha(y, wq, wk, wv, bq, bk, bv, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"],
                     d // 64, keys)
        y = _ln(x, w[p + "norm2.weight"], w[p + "norm2.bias"])
        x = x + np.maximum(y @ w[p + "linear1.weight"].T + w[p + "linear1.bias"], 0) @ w[p + "linear2.weight"].T \
            + w[p + "linear2.bias"]
    m = x[np.arange(b)[:, None], mpos]
    sc = _gelu(_ln(m, w["scorer.0.weight"], w["scorer.0.bias"]) @ w["scorer.1.weight"].T + w["scorer.1.bias"])
    logits = np.where(mmask, (sc @ w["scorer.3.weight"].T + w["scorer.3.bias"])[..., 0], -1e4)
    pr = _softmax(logits)
    k = np.maximum(mmask.sum(-1), 2).astype(np.float64)
    ent = -(pr * np.log(np.maximum(pr, 1e-9))).sum(-1) / np.log(k)
    top = -np.sort(-pr, -1)[:, :2]
    feats = np.stack([top[:, 0], top[:, 0] - top[:, 1], ent, k / 255.0], -1)
    a = _gelu(np.concatenate([x[:, 0], feats], -1) @ w["act_head.0.weight"].T + w["act_head.0.bias"])
    return logits, a @ w["act_head.2.weight"].T + w["act_head.2.bias"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    rng = np.random.default_rng(7)
    w = random_checkpoint(rng)
    d = tmp_path_factory.mktemp("laya")
    write_safetensors(d / "model.safetensors", w)
    st = SafeTensors(d / "model.safetensors")
    model = build_model(st, ENC, 2, data_path=d / "model.onnx.data")
    st.close()
    onnx = _onnx()
    onnx.save_model(model, str(d / "model.onnx"))
    onnx.checker.check_model(str(d / "model.onnx"))
    return d, w


def test_converted_graph_matches_numpy_reference(tiny):
    from edgewatch import winrt

    ort = winrt.import_onnxruntime()
    d, w = tiny
    sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1)
    b, s, k = 3, 23, 4                      # longer than the sliding window (8) so both masks matter
    ids = rng.integers(4, ENC["vocab_size"], (b, s))
    att = np.ones((b, s), np.int64)
    att[1, 15:] = 0                          # padded rows, as in a batch of questions
    att[2, 9:] = 0
    mpos = np.array([[3, 6, 9, 12], [2, 5, 0, 0], [1, 4, 7, 0]], np.int64)
    mmask = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    qtype = np.array([0, 2, 1], np.int64)
    logits, act = sess.run(None, {"input_ids": ids.astype(np.int64), "attention_mask": att, "marker_pos": mpos,
                                  "marker_mask": mmask, "qtype": qtype})
    ref_logits, ref_act = reference(w, ids, att, mpos, mmask, qtype)
    assert np.abs(logits[mmask] - ref_logits[mmask]).max() < 2e-4
    assert (logits[~mmask] == -1e4).all()
    assert np.abs(act - ref_act).max() < 2e-3 * max(1.0, np.abs(ref_act).max())


def test_safetensors_reader_bf16(tmp_path):
    x = np.array([1.5, -2.25, 3.0e-3], np.float32)
    bf16 = (x.view(np.uint32) >> 16).astype(np.uint16)
    h = json.dumps({"t": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}}).encode()
    h += b" " * ((-len(h)) % 8)
    (tmp_path / "m.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + bf16.tobytes())
    st = SafeTensors(tmp_path / "m.safetensors")
    got = st.get("t")
    st.close()
    assert np.allclose(got, x, rtol=1e-2)


# ---------------------------------------------------------------- prompt building and decoding

class WordTok:
    """A whitespace tokenizer with laya's special tokens, standing in for the real one."""

    def __init__(self):
        self.mask_token = "[MASK]"
        self.cls_token_id, self.sep_token_id, self.pad_token_id, self.mask_token_id = 1, 2, 0, 3
        self.vocab: dict[str, int] = {}

    def encode(self, text):
        return [self.vocab.setdefault(t, 10 + len(self.vocab)) for t in text.split()]


def test_build_sequence_layout_and_budgets():
    tok = WordTok()
    q = laya.to_internal({"type": "choice", "instructions": "Which [MASK] posture?",
                          "criteria": {"standing": "upright", "lying": "", "other": None}})
    ids, markers = laya.build_sequence(tok, {"a": 1}, q, max_len=64, head_max_len=32)
    assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
    assert [ids[m] for m in markers] == [tok.mask_token_id] * 3
    assert laya.render_options(q) == ["standing: upright", "lying", "other"]   # "" and None: label only
    head = ids[1:ids.index(tok.sep_token_id)]
    assert head == tok.encode("choice question: Which   posture?")             # [MASK] in text -> space
    # the state is JSON with insertion order, cut to the room left
    ids2, _ = laya.build_sequence(tok, "w " * 100, q, max_len=40, head_max_len=32)
    assert len(ids2) == 40 and ids2[-1] == tok.sep_token_id
    noul = laya.to_internal({"type": "noul", "instructions": "x"})
    assert laya.render_options(noul) == ["false: no, the statement does not hold", "true: yes, the statement holds"]
    score = laya.to_internal({"type": "score", "instructions": "x", "criteria": ["low", {"desc": "high"}]})
    assert laya.render_options(score) == ["level 0: low", 'level 1: {"desc": "high"}']


def test_too_many_options_are_squeezed_evenly():
    tok = WordTok()
    crit = {f"o{i}": "a b c d e f g h i j" for i in range(12)}
    ids, markers = laya.build_sequence(tok, "s", laya.to_internal({"type": "choice", "instructions": "q",
                                                                    "criteria": crit}), 512, 64)
    assert len(markers) == 12
    per = max(4, (64 - 16) // 12)
    assert all(b - a == per for a, b in zip(markers, markers[1:]))


def test_decode_uses_bucket_temperature_then_type_fallback():
    cfg = {"temperature": [2.0, 1.0, 4.0], "temperature_by_options": {"choice:3-5": 0.5}}
    q = laya.to_internal({"type": "choice", "instructions": "x", "criteria": ["a", "b", "c"]})
    a = laya.decode(np.array([1.0, 0.0, 0.0]), np.array([5.0, -5.0]), q, cfg)
    p = np.exp(np.array([2.0, 0.0, 0.0]))
    assert a["choice"] == "a" and abs(a["probabilities"]["a"] - p[0] / p.sum()) < 1e-4
    n = laya.decode(np.array([0.0, 2.0]), np.array([0.0, 0.0]), laya.to_internal({"type": "noul", "instructions": "x"}), cfg)
    assert abs(n["noul"] - 1 / (1 + math.exp(-0.5))) < 1e-4 and n["action"]["act_probability"] == 0.5
    sq = laya.to_internal({"type": "score", "instructions": "x", "criteria": ["0", "1", "2", "3"]})
    s = laya.decode(np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0]), sq, {})
    assert s["score"] == 1.5 and s["confidence"] == 0.0


# ---------------------------------------------------------------- end to end with a tiny tokenizer

@pytest.fixture
def tiny_dir(tiny, tmp_path):
    import shutil

    from tokenizers import Tokenizer, models, pre_tokenizers

    d, _ = tiny
    words = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"] + [f"w{i}" for i in range(ENC["vocab_size"] - 5)]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.add_special_tokens(["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"])
    tk.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(
        {"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]", "mask_token": "[MASK]"}))
    (tmp_path / "rl_agent_config.json").write_text(json.dumps(
        {"max_len": 64, "head_max_len": 32, "temperature": [1.5, 1.2, 2.0], "temperature_by_options": {}}))
    shutil.copy(d / "model.onnx", tmp_path / "model.onnx")
    shutil.copy(d / "model.onnx.data", tmp_path / "model.onnx.data")
    return tmp_path


def test_decider_answers_in_the_jev_shape(tiny_dir, settings):
    dec = laya.LayaDecider(tiny_dir, precision="fp32", threads=1)
    try:
        assert dec.health()
        d = dec.decide("w1 w2 w3 w4 w5 w6", settings.questions["questions"])
    finally:
        dec.close()
    assert set(d.answers) == set(settings.questions["questions"])
    assert 0.0 <= d.answers["fell"].p_yes <= 1.0
    post = d.answers["posture"]
    assert abs(sum(post.probabilities.values()) - 1.0) < 2e-3 and post.prediction in post.probabilities
    assert d.answers["concern"].prediction in range(4)
    assert d.input_tokens > 0 and d.server_model_ms is not None


def test_decider_can_be_cut_short(tiny_dir):
    dec = laya.LayaDecider(tiny_dir, precision="fp32", threads=1)
    try:
        with pytest.raises(laya.LayaCancelled):
            dec.decide("w1 " * 50, {f"q{i}": {"type": "noul", "instructions": "w2"} for i in range(64)},
                       should_stop=lambda: True)
    finally:
        dec.close()


def _engine(settings, tiny_dir, **laya_cfg):
    from edgewatch.semantic import SemanticEngine

    settings.models.setdefault("deciders", {})["laya-tiny"] = {"backend": "laya_onnx", "model_dir": str(tiny_dir),
                                                               "precision": "fp32"}
    settings.pipeline["laya"] = {"enabled": True, "model": "laya-tiny", "threads": 1, **laya_cfg}
    settings.pipeline["openjev"] = {"enabled": False, "fallback": "vlm_direct"}
    settings.pipeline.setdefault("semantic", {}).update({"vlm": "none", "speed_words": True,
                                                         "direct_motion": {"fast_peak_hps": 0.85}})
    return SemanticEngine(settings)


def test_engine_decides_with_laya_and_takes_fell_from_the_tracker(tiny_dir, settings):
    from edgewatch.events import Event

    eng = _engine(settings, tiny_dir)
    asked = []
    real = eng.jev.decide
    eng.jev.decide = lambda state, qs, **kw: asked.append((state, set(qs))) or real(state, qs, **kw)
    try:
        assert eng.decision_source == "laya" and eng.decider_name == "laya-tiny"
        fall = {"drop_frac": 0.66, "duration_s": 0.7, "t_start_rel": -0.7, "t_end_rel": 0.0, "peak_speed_hps": 2.1,
                "aspect_now": 1.4, "h_frac_now": 0.3}
        ev = Event("descent", 10.0, 1, fall)
        r = eng.analyze(ev, [], motion={**fall, "t_event": 10.0})
        state, qs = asked[-1]
        assert "fell" not in qs and "descent" not in qs and "on_floor" in qs   # the tracker answers those two
        assert "fast, sudden drop" in state                                    # speed in words for Laya
        assert r["decision_source"] == "laya" and r["motion"]["fast"] is True
        assert r["decision"]["answers"]["fell"]["by"] == "tracker"
        assert r["decision"]["answers"]["descent"]["prediction"] == "uncontrolled"
        assert "laya-tiny" in r["decision"]["model"] and r["summary"]["p_fell"] in (0.0, 1.0)
        # a recheck reads how the person went down, from the incident's descent
        r2 = eng.analyze(Event("recheck", 22.0, 1, {"since_open_s": 12}), [], motion={**fall, "t_event": 10.0})
        assert "Earlier, at -12.0s, the person went down" in asked[-1][0] and r2["decision_source"] == "laya"
        # no descent measured: Laya answers every question itself
        eng.analyze(Event("low_posture", 40.0, 1, {"low_for_s": 10}), [], motion=None)
        assert asked[-1][1] == set(settings.questions["questions"])
    finally:
        eng.close()


def test_engine_takes_listed_answers_from_the_vlm(tiny_dir, settings):
    from edgewatch.events import Event
    from edgewatch.semantic import SemanticEngine
    from edgewatch.vlm import VLMHandle
    from edgewatch.vlm.base import VLMResult

    class Client:
        def chat(self, images, prompt, **kw):
            self.prompt = prompt
            return VLMResult('{"person_present": true, "posture": "lying", "on_floor": true}', "fake", 10.0)

        def close(self):
            pass

    _engine(settings, tiny_dir, from_vlm=["person_present"]).close()   # registers laya-tiny
    settings.pipeline["semantic"].update({"evidence": "direct", "evidence_questions": ["person_present", "posture", "on_floor"]})
    client = Client()
    eng = SemanticEngine(settings, handle=VLMHandle(client, None, {"name": "fake", "max_images": 1}, 1.0))
    asked = []
    real = eng.jev.decide
    eng.jev.decide = lambda state, qs, **kw: asked.append((state, set(qs))) or real(state, qs, **kw)
    try:
        r = eng.analyze(Event("low_posture", 30.0, 1, {"low_for_s": 8}), [], motion=None)
        assert "fell" not in client.prompt and '"posture"' in client.prompt     # the VLM: perception only
        state, qs = asked[-1]
        assert "person_present" not in qs and "fell" in qs                       # Laya: the rest
        assert "Person lying down, on the floor." in state
        a = r["decision"]["answers"]["person_present"]
        assert a["by"] == "vlm" and a["prediction"] is True and r["summary"]["p_person"] == 1.0
        assert r["description"] == "Person lying down, on the floor."           # no description from the VLM
    finally:
        eng.close()


def test_engine_without_tracker_fusion_asks_laya_everything(tiny_dir, settings):
    from edgewatch.events import Event

    eng = _engine(settings, tiny_dir, fell_from_tracker=False)
    try:
        r = eng.analyze(Event("descent", 10.0, 1, {"peak_speed_hps": 2.0}), [], motion={"peak_speed_hps": 2.0, "t_event": 10.0})
        assert set(r["decision"]["answers"]) == set(settings.questions["questions"])
        assert "by" not in r["decision"]["answers"]["fell"] and r["motion"] is None
    finally:
        eng.close()


def test_missing_laya_falls_back_to_vlm_direct(settings, tmp_path):
    from edgewatch.semantic import SemanticEngine

    settings.models.setdefault("deciders", {})["laya-missing"] = {"backend": "laya_onnx", "model_dir": str(tmp_path),
                                                                  "precision": "int8"}
    settings.pipeline["laya"] = {"enabled": True, "model": "laya-missing"}
    settings.pipeline["openjev"] = {"enabled": False, "fallback": "vlm_direct"}
    settings.pipeline.setdefault("semantic", {})["vlm"] = "none"
    eng = SemanticEngine(settings)
    assert eng.decider_kind is None and "laya install" in eng.decider_error
    assert eng.decision_source == "none"          # no VLM either in this test, so nothing decides
    eng.close()


# ---------------------------------------------------------------- the real checkpoint, when installed

@pytest.mark.skipif(not (ROOT / "models/laya/en/fixtures/gate_rows_en_s256.json").exists()
                    or not (ROOT / "models/laya/en/model.onnx").exists(), reason="laya-en not installed")
def test_real_checkpoint_matches_official_laya():
    from edgewatch.decision.laya_setup import check

    model = laya.LayaModel(ROOT / "models/laya/en", "fp32", threads=4)
    r = check(model, ROOT / "models/laya/en/fixtures/gate_rows_en_s256.json", limit=6)
    assert r["token_ids_equal"] == r["rows"] and r["markers_equal"] == r["rows"]
    assert r["argmax_equal"] == r["rows"] and r["max_abs_dp"] < 1e-3
