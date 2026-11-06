"""LFM2-VL / LFM2.5-VL on ONNX Runtime, without PyTorch.

* Lfm2VlImageProcessor / prompt expansion: a numpy + PIL port of transformers 5.22.1
  (models/lfm2_vl/image_processing_lfm2_vl.py and processing_lfm2_vl.py), whose own versions
  need torchvision. Same smart resize (multiples of 32 within 64..256 image tokens), 512 px
  tiling with a thumbnail for large images, 16 px patches flattened as (y, x, channel), padding
  to max_num_patches, and the <|image_start|> ... <|image_end|> token layout.
* OrtLfm2VL: the generation loop of Liquid AI's ONNX model cards: vision encoder -> image
  embeddings spliced into the token embeddings -> stateful decoder with LFM2's conv and KV caches,
  greedy decoding. Works with both Liquid layouts (vision_encoder / embed_tokens /
  decoder_model_merged in LFM2.5-VL-450M-ONNX; embed_images / embed_tokens / decoder in
  LFM2.5-VL-1.6B-ONNX); the registry names the three files.

The number of <image> tokens built here must equal the number of embeddings the vision encoder
returns; chat() checks it on every call, which catches any preprocessing drift.
"""
from __future__ import annotations

import io
import json
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .base import VLMResult

IMAGE_TOKEN, IMAGE_START, IMAGE_END, THUMBNAIL = "<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>"


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor  # Python's round (banker's), as in transformers


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            target_area = image_size * image_size * ratio[0] * ratio[1]
            if area > 0.5 * target_area:
                best_ratio = ratio
    return best_ratio


@lru_cache(maxsize=64)
def target_ratios(min_tiles: int, max_tiles: int) -> list[tuple[int, int]]:
    ratios = [(w, h) for n in range(min_tiles, max_tiles + 1) for w in range(1, n + 1) for h in range(1, n + 1)
              if min_tiles <= w * h <= max_tiles]
    return sorted(set(ratios), key=lambda x: x[0] * x[1])


class Lfm2VlImageProcessor:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.downsample = int(cfg.get("downsample_factor", 2))
        self.splitting = bool(cfg.get("do_image_splitting", True))
        self.min_tiles = int(cfg.get("min_tiles", 2))
        self.max_tiles = int(cfg.get("max_tiles", 10))
        self.use_thumbnail = bool(cfg.get("use_thumbnail", True))
        self.min_tokens = int(cfg.get("min_image_tokens", 64))
        self.max_tokens = int(cfg.get("max_image_tokens", 256))
        self.patch = int(cfg.get("encoder_patch_size", 16))
        self.tile = int(cfg.get("tile_size", 512))
        self.tolerance = float(cfg.get("max_pixels_tolerance", 2.0))
        self.rescale = float(cfg.get("rescale_factor", 1 / 255))
        self.mean = np.asarray(cfg.get("image_mean", [0.5, 0.5, 0.5]), np.float32)
        self.std = np.asarray(cfg.get("image_std", [0.5, 0.5, 0.5]), np.float32)
        self.max_num_patches = max(self.max_tokens * self.downsample ** 2,
                                   (self.tile // self.patch) ** 2 if self.splitting else 0)

    def smart_resize(self, height: int, width: int) -> tuple[int, int]:
        """(width, height) divisible by patch * downsample with 64..256 image tokens, aspect kept."""
        f = self.patch * self.downsample
        min_px = self.min_tokens * self.patch ** 2 * self.downsample ** 2
        max_px = self.max_tokens * self.patch ** 2 * self.downsample ** 2
        h_bar = max(f, round_by_factor(height, f))
        w_bar = max(f, round_by_factor(width, f))
        if h_bar * w_bar > max_px:
            beta = math.sqrt((height * width) / max_px)
            h_bar = max(f, math.floor(height / beta / f) * f)
            w_bar = max(f, math.floor(width / beta / f) * f)
        elif h_bar * w_bar < min_px:
            beta = math.sqrt(min_px / (height * width))
            h_bar = math.ceil(height * beta / f) * f
            w_bar = math.ceil(width * beta / f) * f
        return w_bar, h_bar

    def is_too_large(self, height: int, width: int) -> bool:
        f = self.patch * self.downsample
        h_bar = max(self.patch, round_by_factor(height, f))
        w_bar = max(self.patch, round_by_factor(width, f))
        return h_bar * w_bar > self.max_tokens * self.patch ** 2 * self.downsample ** 2 * self.tolerance

    def grid_layout(self, height: int, width: int) -> tuple[int, int]:
        min_t, max_t = (self.min_tiles, self.max_tiles) if self.splitting else (1, 1)
        return find_closest_aspect_ratio(width / height, target_ratios(min_t, max_t), width, height, self.tile)

    def tokens_per_tile(self) -> int:
        d = math.ceil((self.tile // self.patch) / self.downsample)
        return d * d

    def tokens_for_image(self, height: int, width: int) -> int:
        return (math.ceil((height // self.patch) / self.downsample) * math.ceil((width // self.patch) / self.downsample))

    def __call__(self, image, pad: str = "max") -> dict:
        """image: RGB PIL image. Returns the encoder inputs and the layout used for the prompt.

        pad="max" pads every tile to max_num_patches (1024) like transformers; pad="tight" pads only to
        this image's largest tile. The encoder's num_patches axis is dynamic and masked, so both give
        bit-identical embeddings (checked on LFM2.5-VL-450M, fp16 and q8 encoders), and a 384 px frame
        encodes ~3.5x faster tight."""
        from PIL import Image

        width, height = image.size
        min_t, max_t = (self.min_tiles, self.max_tiles) if self.splitting else (1, 1)
        new_w, new_h = self.smart_resize(height, width)
        if self.is_too_large(height, width) and not (min_t == max_t == 1):
            gw, gh = self.grid_layout(height, width)
            big = image.resize((self.tile * gw, self.tile * gh), Image.BILINEAR)
            tiles = [big.crop((c * self.tile, r * self.tile, (c + 1) * self.tile, (r + 1) * self.tile))
                     for r in range(gh) for c in range(gw)]
            if self.use_thumbnail and gw * gh != 1:
                tiles.append(image.resize((new_w, new_h), Image.BILINEAR))
            rows, cols = gh, gw
        else:
            tiles, rows, cols = [image.resize((new_w, new_h), Image.BILINEAR)], 1, 1
        p, n_max = self.patch, self.max_num_patches
        if pad == "tight":
            n_max = max((t.size[0] // p) * (t.size[1] // p) for t in tiles)
        pv = np.zeros((len(tiles), n_max, p * p * 3), np.float32)
        mask = np.zeros((len(tiles), n_max), np.int64)
        shapes = np.zeros((len(tiles), 2), np.int64)
        for i, t in enumerate(tiles):
            arr = (np.asarray(t, np.float32) * self.rescale - self.mean) / self.std  # H, W, C
            nph, npw = arr.shape[0] // p, arr.shape[1] // p
            patches = arr[:nph * p, :npw * p].reshape(nph, p, npw, p, 3).transpose(0, 2, 1, 3, 4).reshape(nph * npw, -1)
            pv[i, :len(patches)] = patches
            mask[i, :len(patches)] = 1
            shapes[i] = (nph, npw)
        return {"pixel_values": pv, "pixel_attention_mask": mask, "spatial_shapes": shapes,
                "rows": rows, "cols": cols, "size": (new_h, new_w)}

    def placeholder(self, info: dict, special_tokens: bool = True) -> str:
        rows, cols = info["rows"], info["cols"]
        n_img = self.tokens_for_image(*info["size"])
        parts = [IMAGE_START] if special_tokens else []
        if rows > 1 or cols > 1:
            for r in range(rows):
                for c in range(cols):
                    if special_tokens:
                        parts.append(f"<|img_row_{r + 1}_col_{c + 1}|>")
                    parts.append(IMAGE_TOKEN * self.tokens_per_tile())
            if self.use_thumbnail:
                if special_tokens:
                    parts.append(THUMBNAIL)
                parts.append(IMAGE_TOKEN * n_img)
        else:
            parts.append(IMAGE_TOKEN * n_img)
        if special_tokens:
            parts.append(IMAGE_END)
        return "".join(parts)

    def expected_tokens(self, info: dict) -> int:
        n_img = self.tokens_for_image(*info["size"])
        if info["rows"] > 1 or info["cols"] > 1:
            return info["rows"] * info["cols"] * self.tokens_per_tile() + (n_img if self.use_thumbnail else 0)
        return n_img


def build_prompt(text: str, n_images: int, system: str | None = None, bos: str = "<|startoftext|>") -> str:
    """The checkpoint's chat template for one user turn: images first, then the text."""
    s = bos
    if system:
        s += f"<|im_start|>system\n{system}<|im_end|>\n"
    return s + "<|im_start|>user\n" + IMAGE_TOKEN * n_images + text.replace(IMAGE_TOKEN, "") + "<|im_end|>\n<|im_start|>assistant\n"


def expand_images(prompt: str, placeholders: list[str]) -> str:
    parts = prompt.split(IMAGE_TOKEN)
    if len(parts) != len(placeholders) + 1:
        raise ValueError(f"prompt has {len(parts) - 1} <image> slots for {len(placeholders)} images")
    out = [parts[0]]
    for ph, rest in zip(placeholders, parts[1:]):
        out += [ph, rest]
    return "".join(out)


_ORT_TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(int64)": np.int64,
              "tensor(int32)": np.int32}


class OrtLfm2VL:
    def __init__(self, model_dir: str | Path, files: dict, name: str = "lfm2-vl", threads: int | None = None,
                 spinning: bool = False, pad: str = "tight"):
        from tokenizers import Tokenizer

        from ..winrt import import_onnxruntime

        ort = import_onnxruntime()
        self._ort = ort
        self.name = name
        self.pad = pad
        d = Path(model_dir)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        # Spinning thread pools are faster alone but fight the detector's session for the same cores
        # (prefill ran ~6x slower with both spinning); in the pipeline idle threads should sleep.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if spinning else "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        t0 = time.perf_counter()
        self.vision = ort.InferenceSession(str(d / files["vision"]), opts, providers=prov)
        self.embed = ort.InferenceSession(str(d / files["embed"]), opts, providers=prov)
        self.decoder = ort.InferenceSession(str(d / files["decoder"]), opts, providers=prov)
        self.load_s = time.perf_counter() - t0
        pre = d / "preprocessor_config.json"
        self.proc = Lfm2VlImageProcessor(json.loads(pre.read_text()) if pre.exists() else None)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        tcfg = _read_json(d / "tokenizer_config.json")
        gcfg = _read_json(d / "generation_config.json")
        self.bos = tcfg.get("bos_token") or "<|startoftext|>"
        if isinstance(self.bos, dict):
            self.bos = self.bos.get("content", "<|startoftext|>")
        self.image_token_id = self.tok.token_to_id(IMAGE_TOKEN)
        eos = gcfg.get("eos_token_id", [])
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        for t in ("<|im_end|>", "<|endoftext|>"):
            if self.tok.token_to_id(t) is not None:
                self.eos_ids.add(self.tok.token_to_id(t))
        self.dec_inputs = {i.name: i for i in self.decoder.get_inputs()}
        self.dec_outputs = [o.name for o in self.decoder.get_outputs()]
        self.embeds_dtype = _ORT_TYPES.get(self.dec_inputs["inputs_embeds"].type, np.float32)
        self.vis_inputs = {i.name for i in self.vision.get_inputs()}
        self.embed_input = self.embed.get_inputs()[0].name

    def _init_cache(self) -> dict:
        cache = {}
        for name, inp in self.dec_inputs.items():
            if name in ("inputs_embeds", "attention_mask", "position_ids"):
                continue
            shape = [d if isinstance(d, int) else 1 for d in inp.shape]
            for i, dim in enumerate(inp.shape):
                if isinstance(dim, str) and "sequence" in dim.lower():
                    shape[i] = 0
            cache[name] = np.zeros(shape, dtype=_ORT_TYPES.get(inp.type, np.float32))
        return cache

    def chat(self, images: list[bytes], prompt: str, system: str | None = None, max_tokens: int = 96,
             temperature: float = 0.1, json_schema: dict | None = None, seed: int = 0,
             should_stop=None) -> VLMResult:
        """should_stop: optional callable; True ends the call early. It is checked before every decode
        step and, through ONNX Runtime's RunOptions.terminate, also cuts a running vision or prefill pass."""
        from PIL import Image

        t0 = time.perf_counter()
        preempted = False
        ro, stop_watch = self._watch(should_stop)
        run = (lambda sess, feed: sess.run(None, feed, ro)) if ro is not None else (lambda sess, feed: sess.run(None, feed))
        positions = np.zeros(0, np.int64)
        try:
            pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
            infos = [self.proc(im, pad=self.pad) for im in pil]
            text = expand_images(build_prompt(prompt, len(pil), system, self.bos), [self.proc.placeholder(i) for i in infos])
            ids = np.array([self.tok.encode(text, add_special_tokens=False).ids], np.int64)
            t_pre = time.perf_counter()
            embeds = self.embed.run(None, {self.embed_input: ids})[0]
            positions = np.where(ids[0] == self.image_token_id)[0]
            if infos:
                chunks = []
                for info in infos:
                    feed = {k: info[k] for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes") if k in self.vis_inputs}
                    out = run(self.vision, feed)[0]
                    out = out.reshape(-1, out.shape[-1])
                    if len(out) != self.proc.expected_tokens(info):
                        raise ValueError(f"vision encoder returned {len(out)} embeddings, the prompt layout expects "
                                         f"{self.proc.expected_tokens(info)} (rows={info['rows']}, cols={info['cols']}, "
                                         f"size={info['size']})")
                    chunks.append(out)
                img = np.concatenate(chunks)
                if len(img) != len(positions):
                    raise ValueError(f"{len(positions)} <image> tokens in the prompt, {len(img)} image embeddings")
                embeds[0, positions] = img.astype(embeds.dtype)
            t_vis = time.perf_counter()
            cache = self._init_cache()
            seq_len, gen, t_first = ids.shape[1], [], None
            x = embeds.astype(self.embeds_dtype)
            for step in range(int(max_tokens)):
                if should_stop is not None and should_stop():
                    preempted = True
                    break
                if step:
                    x = self.embed.run(None, {self.embed_input: np.array([[gen[-1]]], np.int64)})[0].astype(self.embeds_dtype)
                total = seq_len + len(gen)
                feed = {"inputs_embeds": x, "attention_mask": np.ones((1, total), np.int64), **cache}
                if "position_ids" in self.dec_inputs:
                    start = total - x.shape[1]
                    feed["position_ids"] = np.arange(start, total, dtype=np.int64)[None]
                outs = run(self.decoder, feed)
                nxt = int(np.argmax(outs[0][0, -1]))
                if t_first is None:
                    t_first = time.perf_counter()
                for name, val in zip(self.dec_outputs[1:], outs[1:]):
                    past = name.replace("present_conv", "past_conv").replace("present.", "past_key_values.")
                    if past in cache:
                        cache[past] = val
                if nxt in self.eos_ids:
                    break
                gen.append(nxt)
            t_end = time.perf_counter()
        except Exception as e:  # the pipeline keeps running; the error is reported with the result
            if ro is not None and ro.terminate:  # cut short by should_stop mid-pass
                return VLMResult("", self.name, (time.perf_counter() - t0) * 1e3, n_images=len(images),
                                 stages={"preempted": True, "image_tokens": int(len(positions))})
            return VLMResult("", self.name, (time.perf_counter() - t0) * 1e3, n_images=len(images),
                             error=f"{type(e).__name__}: {e}")
        finally:
            if stop_watch is not None:
                stop_watch.set()
        n = len(gen)
        t_first = t_first or t_end
        gen_s = t_end - t_first
        return VLMResult(self.tok.decode(gen, skip_special_tokens=True).strip(), self.name, (t_end - t0) * 1e3,
                         ttft_ms=(t_first - t0) * 1e3, prompt_tokens=int(seq_len), prompt_ms=(t_first - t_pre) * 1e3,
                         completion_tokens=n, gen_ms=gen_s * 1e3, gen_tok_s=(n - 1) / gen_s if n > 1 and gen_s > 0 else None,
                         n_images=len(images), stages={"preprocess_ms": round((t_pre - t0) * 1e3, 1),
                                                       "vision_ms": round((t_vis - t_pre) * 1e3, 1),
                                                       "prefill_ms": round((t_first - t_vis) * 1e3, 1),
                                                       "image_tokens": int(len(positions)), "preempted": preempted})

    def _watch(self, should_stop):
        """(RunOptions, stop event): a daemon thread polls should_stop every 20 ms and sets terminate."""
        ort = getattr(self, "_ort", None)
        if should_stop is None or ort is None:
            return None, None
        ro, done = ort.RunOptions(), threading.Event()

        def poll():
            while not done.wait(0.02):
                if should_stop():
                    ro.terminate = True
                    return

        threading.Thread(target=poll, name="vlm-preempt", daemon=True).start()
        return ro, done

    def close(self) -> None:
        pass


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
