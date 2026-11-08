"""Convert vicksam/fer-model's FER-Plus model (.tflite) to ONNX for the emotion profile's `ferplus` backend,
and check the result against TensorFlow's TFLite interpreter and the Keras .h5 it was exported from.

Needs TensorFlow (2.19 works), tf2onnx and onnxruntime, in an environment of their own, e.g.:
    py -3.12 -m venv C:\\tfconv && C:\\tfconv\\Scripts\\python -m pip install tensorflow==2.19.1 tf_keras==2.19.0 tf2onnx onnxruntime opencv-python
    C:\\tfconv\\Scripts\\python scripts/convert_fer_model.py --src ~/custom-emotion-model/fer-model --out models/emotion/ferplus_pd.onnx
(tf2onnx upgrades protobuf beyond what TensorFlow 2.19 accepts; that is why it gets its own venv.)
On Windows with an old VC++ runtime, pass --preload models/runtime/msvcp140.dll (edgewatch copies a newer
msvcp140 there).

The model ends in logits (no softmax); edgewatch's FerPlusModel applies the softmax. The fer-model repo has
no license file, so the weights stay out of git (models/ is git-ignored).
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="~/custom-emotion-model/fer-model", help="the fer-model checkout")
    ap.add_argument("--model", default="ferplus_model_pd_best", help="model/<name>.tflite (and .h5)")
    ap.add_argument("--out", default="models/emotion/ferplus_pd.onnx")
    ap.add_argument("--preload", help="a msvcp140.dll to load before TensorFlow (old VC++ runtimes)")
    args = ap.parse_args()
    if args.preload:
        ctypes.WinDLL(os.path.abspath(args.preload))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    src = Path(args.src).expanduser()
    tfl, h5, out = src / "model" / f"{args.model}.tflite", src / "model" / f"{args.model}.h5", Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tf2onnx.convert.from_tflite(str(tfl), output_path=str(out), opset=17)

    x = np.random.default_rng(0).random((24, 48, 48, 1), dtype=np.float32)
    it = tf.lite.Interpreter(model_path=str(tfl))
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    ref = []
    for xi in x:
        it.set_tensor(i, xi[None])
        it.invoke()
        ref.append(it.get_tensor(o)[0])
    ref = np.array(ref)
    s = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = s.run(None, {s.get_inputs()[0].name: x})[0]
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB; ONNX vs TFLite max |diff| {float(np.abs(got - ref).max()):.2e}, "
          f"same top {int((got.argmax(1) == ref.argmax(1)).sum())}/{len(x)}")
    try:
        import tf_keras

        k = tf_keras.models.load_model(str(h5), compile=False).predict(x, verbose=0)
        print(f"Keras .h5 vs TFLite max |diff| {float(np.abs(k - ref).max()):.2e}")
    except Exception as e:  # the .h5 check is informative only
        print(f"(Keras .h5 not checked: {type(e).__name__})")


if __name__ == "__main__":
    main()
