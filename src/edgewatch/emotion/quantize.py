"""Static int8 copies for the catalog models that publish none: QDQ, per-channel, ONNX Runtime's default int8
types, calibrated on FER2013 Training faces (never PublicTest or PrivateTest).

    py -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz --models-dir models/emotion
    py -m edgewatch.emotion.quantize --data data/vision_bench/fer2013.npz --models-dir models/emotion --check-only

Before a fine-tuned float graph (scripts/train_fer_cnn.py) is quantized, check_float scores it through
SpecClassifier, the catalog spec's own preprocessing, on the PublicTest rows its training sidecar was measured on,
and refuses it when the two accuracies differ by more than 1 point: a graph that is not fed the way it was trained
(normalised twice, say) never reaches the benchmark. --check-only runs just that check. A model that fails or is
refused is reported and the others still run; the exit code is then 1.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .catalog import CLASSIFIERS, ClassifierSpec
from .classifier import EMOTIONS
from .onnx_classifier import preprocess_spec

_PAIRS = (("mini_xception", "mini_xception_int8"), ("mobilenetv3_small", "mobilenetv3_small_int8"),
          ("efficientnet_lite0", "efficientnet_lite0_int8"))
FINE_TUNED = ("mobilenetv3_small", "efficientnet_lite0")   # trained by scripts/train_fer_cnn.py, with a sidecar
FLOAT_STEM = ("mobilenetv3_small",)    # int8 copies whose stem stays float (_stem_nodes)
TOLERANCE_POINTS = 1.0


def calibration_faces(data, n: int = 200, seed: int = 0) -> np.ndarray:
    """n distinct FER2013 Training faces, (n,48,48) uint8."""
    rows = np.random.default_rng(seed).choice(data.rows("Training"), n, replace=False)
    return data.pixels[rows]


def check_float(spec: ClassifierSpec, src: Path, data, threads: int = 4, batch: int = 64) -> dict:
    """Score the fine-tuned float graph `src` through SpecClassifier on the first `publictest_rows` PublicTest rows
    (the rows <src stem>.json, its training sidecar, measured its accuracy on; PrivateTest is never read).

    {"ok", "message", "rows", "ort_accuracy", "sidecar_accuracy", "spec"}: ok is False when the sidecar is missing,
    belongs to another model or lacks its row count, when a full run's size differs from the spec's size_px, or
    when |ORT accuracy - sidecar accuracy| is more than 1 point. A --smoke sidecar is checked at its own size (the
    smoke run trains at 64 px), and `spec` is the spec that was checked."""
    from .onnx_classifier import SpecClassifier

    import cv2

    src = Path(src)
    side_path = src.with_suffix(".json")
    out = {"ok": False, "rows": None, "ort_accuracy": None, "sidecar_accuracy": None, "spec": spec}

    def refuse(why: str) -> dict:
        return {**out, "message": f"{spec.key}: REFUSED, not quantized: {why}"}

    if not side_path.exists():
        return refuse(f"no training sidecar {side_path.name} beside {src.name} to check it against; "
                      "rerun scripts/train_fer_cnn.py")
    side = json.loads(side_path.read_text(encoding="utf-8"))
    if side.get("arch") not in (None, spec.key):
        return refuse(f"{side_path.name} is the sidecar of {side['arch']}, not {spec.key}")
    n, acc = side.get("publictest_rows"), side.get("best_publictest_acc")
    if not n or acc is None:
        return refuse(f"{side_path.name} has no publictest_rows / best_publictest_acc (written before the row count "
                      "was recorded); rerun scripts/train_fer_cnn.py")
    size = int(side.get("size_px", spec.size_px))
    if size != spec.size_px:
        if not side.get("smoke"):
            return refuse(f"trained at {size} px but the catalog spec says size_px {spec.size_px}: set size_px {size} "
                          "in catalog.py first")
        spec = out["spec"] = replace(spec, size_px=size)
    rows = data.rows("PublicTest")[:int(n)]
    if len(rows) < int(n):
        return refuse(f"the sidecar measured {n} PublicTest rows; the data has {len(rows)}")
    model = SpecClassifier(spec, src.parent, threads)
    probs = np.concatenate([model.predict([cv2.cvtColor(p, cv2.COLOR_GRAY2BGR) for p in data.pixels[rows[i:i + batch]]])
                            for i in range(0, len(rows), batch)])
    got = float(np.mean(np.asarray(spec.labels)[probs.argmax(axis=1)] == np.asarray(EMOTIONS)[data.fer_label[rows]]))
    diff = abs(got - float(acc)) * 100
    out.update(rows=len(rows), ort_accuracy=got, sidecar_accuracy=float(acc))
    how = (f"ORT accuracy {got:.4f} on the first {len(rows)} PublicTest rows at {spec.size_px} px, training sidecar "
           f"{float(acc):.4f}: {diff:.2f} points apart (limit {TOLERANCE_POINTS:g})")
    if diff > TOLERANCE_POINTS + 1e-9:
        return refuse(how + "; the graph is not fed the way it was trained (normalised twice, a wrong size or colour?)")
    return {**out, "ok": True, "message": f"{spec.key}: ok, {how}"}


def quantize_int8(spec: ClassifierSpec, src: Path, dst: Path, faces: np.ndarray) -> Path:
    """Write a static QDQ int8 copy of the float graph `src` to `dst`, calibrated on `faces` as the spec
    preprocesses them (one face per calibration row). A FLOAT_STEM model keeps its stem float."""
    from .. import winrt

    winrt.import_onnxruntime()
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    crops = [np.repeat(f[..., None], 3, axis=2) for f in faces]  # grey -> BGR
    x = preprocess_spec(spec, crops)
    name = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(x)

        def get_next(self):
            xi = next(self.it, None)
            return None if xi is None else {name: xi[None]}

    dst = Path(dst)
    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)  # symbolic needs sympy
        _name_nodes(pre)                       # nodes stay float by name, and pre-processing leaves some unnamed
        float_nodes = _infinite_pads(pre) + (_stem_nodes(pre) if spec.key in FLOAT_STEM else [])
        quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        nodes_to_exclude=float_nodes)
    return dst


def _name_nodes(path: Path) -> None:
    """Give every unnamed node of the graph at `path` a unique name, in place. quant_pre_process inlines functions
    (each of MobileNetV3's HardSwishes becomes a HardSigmoid and a Mul) into nodes without names, and
    nodes_to_exclude matches by name: an empty name would exclude every unnamed node at once."""
    import onnx

    model = onnx.load(str(path))
    used = {n.name for n in model.graph.node if n.name}
    unnamed = [(i, n) for i, n in enumerate(model.graph.node) if not n.name]
    for i, n in unnamed:
        name = f"{n.op_type}_{i}"
        while name in used:
            name += "_"
        n.name = name
        used.add(name)
    if unnamed:
        onnx.save(model, str(path))


def _stem_nodes(path: Path) -> list[str]:
    """Every node through the graph's first depthwise convolution (a Conv with group > 1): a MobileNet's stem
    convolution, its activation and the depthwise convolution that reads it. In MobileNetV3-Small one stem channel
    reaches |x| 385 against a median of 4.4, so a shared int8 scale (a step of 3.0) erases 9 of the 16 channels and
    the int8 copy answers at chance; with these nodes float it keeps 63.4% against fp32's 65.2% (docs/VISION_BENCH.md).
    ValueError when there is no depthwise convolution, or a stem node has no name to exclude it by."""
    import onnx

    nodes = onnx.load(str(path)).graph.node
    for i, n in enumerate(nodes):
        if n.op_type == "Conv" and next((a.i for a in n.attribute if a.name == "group"), 1) > 1:
            stem = [m.name for m in nodes[:i + 1]]
            if not all(stem):
                raise ValueError(f"{Path(path).name}: a stem node has no name, so it cannot be kept float")
            return stem
    raise ValueError(f"{Path(path).name}: no depthwise Conv (group > 1), so no stem to keep float")


def _infinite_pads(path: Path) -> list[str]:
    """Pad nodes whose fill value is -inf (the padding a ported max-pool carries): quantizing that constant
    gives a NaN scale and a broken graph, so these nodes stay float."""
    import onnx

    model = onnx.load(str(path))
    consts = {i.name: onnx.numpy_helper.to_array(i) for i in model.graph.initializer}
    return [n.name for n in model.graph.node if n.op_type == "Pad" and len(n.input) > 2
            and n.input[2] in consts and not np.isfinite(consts[n.input[2]]).all()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="fer2013.npz from `bench vision prepare`")
    ap.add_argument("--models-dir", default="models/emotion")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4, help="ONNX Runtime threads for the float check")
    ap.add_argument("--check-only", action="store_true",
                    help="only check the fine-tuned float graphs against their training sidecars; quantize nothing")
    args = ap.parse_args(argv)
    from ..bench.vision_data import load_fer

    models = Path(args.models_dir)
    data = faces = None
    failed: list[str] = []
    for fp32_key, int8_key in _PAIRS:
        if args.check_only and fp32_key not in FINE_TUNED:
            continue
        fp32, int8 = CLASSIFIERS[fp32_key], CLASSIFIERS[int8_key]
        src, dst = models / fp32.file.name, models / int8.file.name
        if not src.exists():
            print(f"skip {int8_key}: {src} missing; build it with: {fp32.file.how}")
            continue
        try:  # one model failing never stops the others
            if data is None:
                data = load_fer(args.data)
            spec = fp32
            if fp32_key in FINE_TUNED:
                checked = check_float(fp32, src, data, args.threads)
                print(checked["message"], flush=True)
                if not checked["ok"]:
                    failed.append(fp32_key)
                    continue
                spec = checked["spec"]
            if args.check_only:
                continue
            if faces is None:
                faces = calibration_faces(data, args.n)
            quantize_int8(spec, src, dst, faces)
            print(f"{int8_key}: {dst} {dst.stat().st_size:,} bytes (float {src.stat().st_size:,})", flush=True)
        except Exception as e:
            print(f"{int8_key}: failed: {type(e).__name__}: {e}", flush=True)
            failed.append(int8_key)
    if failed:
        print(f"not done: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
