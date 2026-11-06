"""Convert a Laya checkpoint (convaiinnovations/laya) to one ONNX graph, without PyTorch.

Laya is a ModernBERT encoder plus a decision head (2 post-norm-first transformer layers, a scorer at
each option's [MASK] marker, an act/escalate head): `DecisionModel.forward` in the checkpoint's
rl_common.py. Its weights are a plain safetensors file, so this module reads them with NumPy and
writes the same computation as standard ONNX operators. That lets Laya run on ONNX Runtime alone,
on machines where PyTorch cannot load (here: a Windows PC whose VC++ runtime is too old for it).

Graph signature, the same as onnx-community/laya-multilingual-ONNX so either export runs in
edgewatch.decision.laya:
  inputs  input_ids [b, s] int64, attention_mask [b, s] int64, marker_pos [b, k] int64,
          marker_mask [b, k] bool, qtype [b] int64 (choice 0, score 1, noul 2)
  outputs logits [b, k] float32 (one per option marker; masked slots -1e4), act_logits [b, 2]

Encoder details follow transformers' ModernBERT (5.x; 4.48+ computes the same): pre-norm layers, no
biases, LayerNorm without bias, layer 0 without attn_norm, fused Wqkv laid out [q | k | v], exact
GELU-gated MLP (Wi -> input, gate), RoPE with rotate_half and one theta per layer type, sliding
layers attending to |i - j| <= local_attention // 2. Checked against the 140 reference rows that
official laya 0.3.4 produced for litert-community/Laya-English-LiteRT (`edgewatch laya check`).
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

NEG = -1e9          # additive attention mask: finite, so fully masked padding rows stay NaN-free
MARKER_FILL = -1e4  # masked option slots, as DecisionModel.forward fills them
OPSET = 20          # standard Gelu (opset 20) and LayerNormalization (17)

_ST_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": "bf16", "F64": np.float64}


# ------------------------------------------------------------------ safetensors without torch

class SafeTensors:
    """Memory-mapped safetensors reader returning float32 NumPy arrays (F16, BF16, F32, F64)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self._base = 8 + n
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def keys(self) -> list[str]:
        return list(self.header)

    def __contains__(self, key: str) -> bool:
        return key in self.header

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self.header[key]["shape"])

    def raw(self, key: str) -> np.ndarray:
        """The tensor in its stored dtype (BF16 comes back as uint16)."""
        info = self.header[key]
        a, b = info["data_offsets"]
        dt = _ST_DTYPES.get(info["dtype"])
        if dt is None:
            raise ValueError(f"{key}: unsupported dtype {info['dtype']}")
        buf = self._mm[self._base + a:self._base + b]
        arr = buf.view(np.uint16 if dt == "bf16" else dt)
        return arr.reshape(info["shape"])

    def get(self, key: str) -> np.ndarray:
        arr = self.raw(key)
        if self.header[key]["dtype"] == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def dtype(self, key: str) -> str:
        return self.header[key]["dtype"]

    def close(self) -> None:
        mm, self._mm = self._mm, None
        if mm is not None and getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()


# ------------------------------------------------------------------ graph builder

def _onnx():
    """onnx, imported after the newer msvcp140 is loaded: onnx's own extension would otherwise pin
    System32's old copy and onnxruntime, imported later in the same process, would crash."""
    from .. import winrt

    winrt.ensure_msvc_runtime()
    import onnx

    return onnx


class _Graph:
    """Tiny helper over onnx.helper that names nodes and writes large weights as external data."""

    def __init__(self, data_path: Path | None):
        TensorProto = _onnx().TensorProto

        self.TP = TensorProto
        self.nodes, self.inits = [], []
        self._n = 0
        self.data_path = data_path
        self._data = open(data_path, "wb") if data_path is not None else None
        self._off = 0

    def name(self, base: str) -> str:
        self._n += 1
        return f"{base}_{self._n}"

    def op(self, op_type: str, inputs: list[str], n_out: int = 1, base: str | None = None, **attrs):
        from onnx import helper

        outs = [self.name(base or op_type.lower()) for _ in range(n_out)]
        self.nodes.append(helper.make_node(op_type, inputs, outs, name=self.name("n_" + op_type), **attrs))
        return outs[0] if n_out == 1 else outs

    def const(self, value, dtype=np.float32, name: str | None = None) -> str:
        from onnx import numpy_helper

        arr = np.asarray(value, dtype=dtype)
        name = name or self.name("const")
        if self._data is not None and arr.nbytes >= 1024:
            self.inits.append(self._external(arr, name))
        else:
            self.inits.append(numpy_helper.from_array(arr, name))
        return name

    def _external(self, arr: np.ndarray, name: str):
        from onnx import TensorProto, helper

        pad = (-self._off) % 64  # keep tensors 64-byte aligned for memory mapping
        if pad:
            self._data.write(b"\0" * pad)
            self._off += pad
        raw = np.ascontiguousarray(arr).tobytes()
        self._data.write(raw)
        t = TensorProto()
        t.name = name
        t.data_type = helper.np_dtype_to_tensor_dtype(arr.dtype)
        t.dims.extend(arr.shape)
        t.data_location = TensorProto.EXTERNAL
        for k, v in (("location", self.data_path.name), ("offset", str(self._off)), ("length", str(len(raw)))):
            e = t.external_data.add()
            e.key, e.value = k, v
        self._off += len(raw)
        return t

    def close(self) -> None:
        if self._data is not None:
            self._data.close()
            self._data = None

    # ---- layers
    def linear(self, x: str, w: np.ndarray, b: np.ndarray | None = None, base: str = "lin") -> str:
        """x @ w.T (+ b), w in PyTorch's [out, in] layout."""
        y = self.op("MatMul", [x, self.const(np.ascontiguousarray(w.T), name=self.name(base + "_w"))], base=base)
        if b is not None:
            y = self.op("Add", [y, self.const(b, name=self.name(base + "_b"))], base=base)
        return y

    def layer_norm(self, x: str, w: np.ndarray, b: np.ndarray | None, eps: float, base: str = "ln") -> str:
        ins = [x, self.const(w, name=self.name(base + "_g"))]
        if b is not None:
            ins.append(self.const(b, name=self.name(base + "_b")))
        return self.op("LayerNormalization", ins, axis=-1, epsilon=float(eps), base=base)

    def gelu(self, x: str) -> str:
        return self.op("Gelu", [x], approximate="none")

    def heads(self, x: str, n_heads: int, head_dim: int) -> str:
        """[b, s, h*d] -> [b, h, s, d]"""
        r = self.op("Reshape", [x, self.const([0, 0, n_heads, head_dim], np.int64)])
        return self.op("Transpose", [r], perm=[0, 2, 1, 3])

    def merge_heads(self, x: str, width: int) -> str:
        t = self.op("Transpose", [x], perm=[0, 2, 1, 3])
        return self.op("Reshape", [t, self.const([0, 0, width], np.int64)])

    def attention(self, q: str, k: str, v: str, mask_add: str, scale: float) -> str:
        kt = self.op("Transpose", [k], perm=[0, 1, 3, 2])
        s = self.op("MatMul", [q, kt])
        s = self.op("Mul", [s, self.const(np.float32(scale))])
        s = self.op("Add", [s, mask_add])
        p = self.op("Softmax", [s], axis=-1)
        return self.op("MatMul", [p, v])


def _rotate_half(g: _Graph, x: str, head_dim: int) -> str:
    half = head_dim // 2
    x1, x2 = g.op("Split", [x, g.const([half, half], np.int64)], n_out=2, axis=-1)
    return g.op("Concat", [g.op("Neg", [x2]), x1], axis=-1)


def _rope(g: _Graph, x: str, cos: str, sin: str, head_dim: int) -> str:
    return g.op("Add", [g.op("Mul", [x, cos]), g.op("Mul", [_rotate_half(g, x, head_dim), sin])])


def inv_freq(theta: float, head_dim: int) -> np.ndarray:
    """1 / theta^(2i/d), in float32 like transformers' default RoPE."""
    exps = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    return (np.float32(1.0) / np.power(np.float32(theta), exps, dtype=np.float32)).astype(np.float32)


def rope_thetas(enc: dict) -> dict[str, float]:
    rp = enc.get("rope_parameters") or {}
    full = (rp.get("full_attention") or {}).get("rope_theta", enc.get("global_rope_theta", 160000.0))
    slide = (rp.get("sliding_attention") or {}).get("rope_theta", enc.get("local_rope_theta", 10000.0))
    return {"full_attention": float(full), "sliding_attention": float(slide)}


def layer_types(enc: dict) -> list[str]:
    n = int(enc["num_hidden_layers"])
    if enc.get("layer_types"):
        return list(enc["layer_types"])
    every = int(enc.get("global_attn_every_n_layers", 3))
    return ["sliding_attention" if i % every else "full_attention" for i in range(n)]


def build_model(st: SafeTensors, enc: dict, head_layers: int = 2, data_path: Path | None = None,
                embeddings_fp16: bool = True):
    """The full Laya forward pass as an onnx.ModelProto (weights external when data_path is given)."""
    onnx = _onnx()
    TensorProto, helper = onnx.TensorProto, onnx.helper

    d = int(enc["hidden_size"])
    n_heads = int(enc["num_attention_heads"])
    hd = d // n_heads
    eps = float(enc.get("norm_eps", 1e-5))
    window = int(enc.get("local_attention", 128)) // 2
    types = layer_types(enc)
    thetas = rope_thetas(enc)
    g = _Graph(data_path)
    try:
        # ---- inputs and masks
        am_f = g.op("Cast", ["attention_mask"], to=TensorProto.FLOAT)
        pad_add = g.op("Mul", [g.op("Sub", [g.const(np.float32(1.0)), am_f]), g.const(np.float32(NEG))])
        full_mask = g.op("Unsqueeze", [pad_add, g.const([1, 2], np.int64)])                    # [b,1,1,s]
        shape_ids = g.op("Shape", ["input_ids"])
        s_len = g.op("Gather", [shape_ids, g.const(1, np.int64)], axis=0)                         # scalar s
        pos_i = g.op("Range", [g.const(0, np.int64), s_len, g.const(1, np.int64)])
        pos = g.op("Cast", [pos_i], to=TensorProto.FLOAT)                                         # [s]
        dist = g.op("Abs", [g.op("Sub", [g.op("Unsqueeze", [pos, g.const([1], np.int64)]),
                                         g.op("Unsqueeze", [pos, g.const([0], np.int64)])])])     # [s,s]
        outside = g.op("Greater", [dist, g.const(np.float32(window))])
        win_add = g.op("Where", [outside, g.const(np.float32(NEG)), g.const(np.float32(0.0))])
        slide_mask = g.op("Add", [full_mask, g.op("Unsqueeze", [win_add, g.const([0, 1], np.int64)])])  # [b,1,s,s]
        masks = {"full_attention": full_mask, "sliding_attention": slide_mask}

        rope = {}
        for kind, theta in thetas.items():
            freqs = g.op("Mul", [g.op("Unsqueeze", [pos, g.const([1], np.int64)]),
                                 g.const(inv_freq(theta, hd)[None, :])])                         # [s, hd/2]
            emb = g.op("Concat", [freqs, freqs], axis=-1)                                         # [s, hd]
            rope[kind] = (g.op("Cos", [emb]), g.op("Sin", [emb]))

        # ---- embeddings
        table = st.raw("encoder.embeddings.tok_embeddings.weight")
        if embeddings_fp16 and st.dtype("encoder.embeddings.tok_embeddings.weight") == "F16":
            h = g.op("Cast", [g.op("Gather", [g.const(table, np.float16, "tok_embeddings"), "input_ids"], axis=0)],
                     to=TensorProto.FLOAT)  # fp16 -> fp32 is exact; keeps 100 MB off disk and RAM
        else:
            h = g.op("Gather", [g.const(st.get("encoder.embeddings.tok_embeddings.weight"), name="tok_embeddings"),
                                "input_ids"], axis=0)
        h = g.layer_norm(h, st.get("encoder.embeddings.norm.weight"), _maybe(st, "encoder.embeddings.norm.bias"), eps,
                         "emb_ln")

        # ---- ModernBERT layers
        for i, kind in enumerate(types):
            p = f"encoder.layers.{i}."
            x = h if p + "attn_norm.weight" not in st else \
                g.layer_norm(h, st.get(p + "attn_norm.weight"), _maybe(st, p + "attn_norm.bias"), eps, f"l{i}_attn_ln")
            qkv = g.linear(x, st.get(p + "attn.Wqkv.weight"), _maybe(st, p + "attn.Wqkv.bias"), f"l{i}_qkv")
            q, k, v = g.op("Split", [qkv, g.const([d, d, d], np.int64)], n_out=3, axis=-1)
            cos, sin = rope[kind]
            q = _rope(g, g.heads(q, n_heads, hd), cos, sin, hd)
            k = _rope(g, g.heads(k, n_heads, hd), cos, sin, hd)
            v = g.heads(v, n_heads, hd)
            a = g.merge_heads(g.attention(q, k, v, masks[kind], hd ** -0.5), d)
            h = g.op("Add", [h, g.linear(a, st.get(p + "attn.Wo.weight"), _maybe(st, p + "attn.Wo.bias"), f"l{i}_wo")])
            m = g.layer_norm(h, st.get(p + "mlp_norm.weight"), _maybe(st, p + "mlp_norm.bias"), eps, f"l{i}_mlp_ln")
            wi = g.linear(m, st.get(p + "mlp.Wi.weight"), _maybe(st, p + "mlp.Wi.bias"), f"l{i}_wi")
            inter = st.shape(p + "mlp.Wi.weight")[0] // 2
            inp, gate = g.op("Split", [wi, g.const([inter, inter], np.int64)], n_out=2, axis=-1)
            mlp = g.linear(g.op("Mul", [g.gelu(inp), gate]), st.get(p + "mlp.Wo.weight"), _maybe(st, p + "mlp.Wo.bias"),
                           f"l{i}_mlp_wo")
            h = g.op("Add", [h, mlp])
        h = g.layer_norm(h, st.get("encoder.final_norm.weight"), _maybe(st, "encoder.final_norm.bias"), eps, "final_ln")

        # ---- decision head: type embedding, nn.TransformerEncoderLayer(norm_first=True, relu) x head_layers
        te = g.op("Gather", [g.const(st.get("type_emb.weight"), name="type_emb"), "qtype"], axis=0)       # [b, d]
        h = g.op("Add", [h, g.op("Unsqueeze", [te, g.const([1], np.int64)])])
        h_heads = d // 64 if d >= 64 else 1  # DecisionModel: nhead = max(1, d // 64)
        h_hd = d // h_heads
        for j in range(head_layers):
            p = f"head.layers.{j}."
            x = g.layer_norm(h, st.get(p + "norm1.weight"), st.get(p + "norm1.bias"), 1e-5, f"h{j}_ln1")
            qkv = g.linear(x, st.get(p + "self_attn.in_proj_weight"), st.get(p + "self_attn.in_proj_bias"), f"h{j}_qkv")
            q, k, v = g.op("Split", [qkv, g.const([d, d, d], np.int64)], n_out=3, axis=-1)
            a = g.attention(g.heads(q, h_heads, h_hd), g.heads(k, h_heads, h_hd), g.heads(v, h_heads, h_hd),
                            full_mask, h_hd ** -0.5)
            a = g.linear(g.merge_heads(a, d), st.get(p + "self_attn.out_proj.weight"), st.get(p + "self_attn.out_proj.bias"),
                         f"h{j}_out")
            h = g.op("Add", [h, a])
            x = g.layer_norm(h, st.get(p + "norm2.weight"), st.get(p + "norm2.bias"), 1e-5, f"h{j}_ln2")
            ff = g.linear(g.op("Relu", [g.linear(x, st.get(p + "linear1.weight"), st.get(p + "linear1.bias"), f"h{j}_ff1")]),
                          st.get(p + "linear2.weight"), st.get(p + "linear2.bias"), f"h{j}_ff2")
            h = g.op("Add", [h, ff])

        # ---- one logit per option marker
        idx = g.op("Unsqueeze", ["marker_pos", g.const([-1], np.int64)])
        mk = g.op("GatherND", [h, idx], batch_dims=1)                                             # [b, k, d]
        sc = g.layer_norm(mk, st.get("scorer.0.weight"), st.get("scorer.0.bias"), 1e-5, "scorer_ln")
        sc = g.gelu(g.linear(sc, st.get("scorer.1.weight"), st.get("scorer.1.bias"), "scorer_1"))
        sc = g.linear(sc, st.get("scorer.3.weight"), st.get("scorer.3.bias"), "scorer_3")
        sc = g.op("Squeeze", [sc, g.const([-1], np.int64)])
        g.op("Where", ["marker_mask", sc, g.const(np.float32(MARKER_FILL))], base="where")
        logits = g.nodes[-1].output[0] = "logits"

        # ---- act head on [pooled CLS, summary of the raw answer distribution]
        pr = g.op("Softmax", [logits], axis=-1)
        kf = g.op("Max", [g.op("ReduceSum", [g.op("Cast", ["marker_mask"], to=TensorProto.FLOAT), g.const([-1], np.int64)],
                               keepdims=0), g.const(np.float32(2.0))])                           # [b]
        plogp = g.op("Mul", [pr, g.op("Log", [g.op("Max", [pr, g.const(np.float32(1e-9))])])])
        ent = g.op("Div", [g.op("Neg", [g.op("ReduceSum", [plogp, g.const([-1], np.int64)], keepdims=0)]),
                           g.op("Log", [kf])])
        top, _ = g.op("TopK", [pr, g.const([2], np.int64)], n_out=2, axis=-1)
        t1, t2 = g.op("Split", [top, g.const([1, 1], np.int64)], n_out=2, axis=-1)                # [b,1] each
        feats = g.op("Concat", [t1, g.op("Sub", [t1, t2]), g.op("Unsqueeze", [ent, g.const([-1], np.int64)]),
                                g.op("Unsqueeze", [g.op("Div", [kf, g.const(np.float32(255.0))]), g.const([-1], np.int64)])],
                     axis=-1)
        pooled = g.op("Gather", [h, g.const(0, np.int64)], axis=1)                                # [b, d]
        act = g.op("Concat", [pooled, feats], axis=-1)
        act = g.gelu(g.linear(act, st.get("act_head.0.weight"), st.get("act_head.0.bias"), "act_0"))
        act = g.linear(act, st.get("act_head.2.weight"), st.get("act_head.2.bias"), "act_2")
        g.nodes[-1].output[0] = "act_logits"

        n_act = st.shape("act_head.2.weight")[0]
        graph = helper.make_graph(
            g.nodes, "laya",
            [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "seq"]),
             helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "seq"]),
             helper.make_tensor_value_info("marker_pos", TensorProto.INT64, ["batch", "markers"]),
             helper.make_tensor_value_info("marker_mask", TensorProto.BOOL, ["batch", "markers"]),
             helper.make_tensor_value_info("qtype", TensorProto.INT64, ["batch"])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "markers"]),
             helper.make_tensor_value_info("act_logits", TensorProto.FLOAT, ["batch", n_act])],
            initializer=g.inits)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="edgewatch")
        model.ir_version = 10
        return model
    finally:
        g.close()


def _maybe(st: SafeTensors, key: str):
    return st.get(key) if key in st else None


# ------------------------------------------------------------------ export + quantize

def export(source: Path, out_dir: Path, quantize: bool = True, keep_fp32: bool = True) -> dict[str, Path]:
    """source: a checkpoint folder (rl_agent_config.json, encoder/config.json, tokenizer/, model.safetensors).
    Writes out_dir/model.onnx (+ model.onnx.data), and model_int8.onnx unless quantize is False."""
    import shutil

    onnx = _onnx()
    source, out_dir = Path(source), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent = json.loads((source / "rl_agent_config.json").read_text(encoding="utf-8"))
    enc = json.loads((source / "encoder" / "config.json").read_text(encoding="utf-8"))
    st = SafeTensors(source / "model.safetensors")
    fp32 = out_dir / "model.onnx"
    try:
        model = build_model(st, enc, int(agent.get("head_layers", 2)), data_path=out_dir / "model.onnx.data")
    finally:
        st.close()
    onnx.save_model(model, str(fp32))
    del model
    onnx.checker.check_model(str(fp32))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (source / "tokenizer" / name).exists():
            shutil.copy(source / "tokenizer" / name, out_dir / name)
    shutil.copy(source / "rl_agent_config.json", out_dir / "rl_agent_config.json")
    out = {"fp32": fp32}
    if quantize:
        out["int8"] = quantize_int8(fp32, out_dir / "model_int8.onnx")
        if not keep_fp32:
            fp32.unlink()
            (out_dir / "model.onnx.data").unlink()
            out.pop("fp32")
    return out


# Kept in float by quantize_int8: each encoder layer's MLP output projection (its input, GELU(x) * gate,
# is heavy-tailed, and per-tensor dynamic activation quantization flattens it) and the whole decision
# head. Measured on 44 official laya reference rows: every MatMul in int8 kept 37/44 top answers
# (largest probability change 0.53); this recipe keeps 43/44 (0.18) at ~2.3x the fp32 speed.
FLOAT_MATMULS = r"^(l\d+_mlp_wo|h\d+_|scorer_|act_)"


def quantize_int8(src: Path, dst: Path) -> Path:
    """Dynamic int8 (per-channel weights, activations quantized per call) for the encoder's attention and
    MLP-input MatMuls; the rest stays fp32 (FLOAT_MATMULS). Embeddings and attention scores stay float."""
    import re

    from .. import winrt

    winrt.import_onnxruntime()
    onnx = _onnx()
    from onnxruntime.quantization import QuantType, quantize_dynamic

    keep = re.compile(FLOAT_MATMULS)
    graph = onnx.load(str(src), load_external_data=False).graph
    exclude = [n.name for n in graph.node if n.op_type == "MatMul" and len(n.input) > 1 and keep.match(n.input[1])]
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     per_channel=True, nodes_to_exclude=exclude, extra_options={"MatMulConstBOnly": True})
    return dst


def param_count(source: Path) -> int:
    st = SafeTensors(Path(source) / "model.safetensors")
    try:
        return int(sum(math.prod(st.shape(k)) for k in st.keys() if k != "temperature"))
    finally:
        st.close()
