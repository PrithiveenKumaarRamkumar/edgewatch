"""Export YOLOv8n to fixed-size ONNX at 640 and 320 for the vision benchmark's person side measurement.

Runs in .venv-torch (ultralytics), from the repo root:
    tpy scripts/export_yolov8n.py --out-dir models/yolo

Ultralytics downloads yolov8n.pt itself and exports with opset 17, simplify=True, dynamic=False. It runs in a
temporary working directory, so neither yolov8n.pt nor its exports land in the repo. Writes
<out-dir>/yolov8n_640.onnx (input 1x3x640x640, output 1x84x8400) and <out-dir>/yolov8n_320.onnx (1x3x320x320,
1x84x2100), ir_version 10 so edgewatch's onnxruntime loads them.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import onnx


def _shape(vi) -> list[int]:
    return [d.dim_value for d in vi.type.tensor_type.shape.dim]


def export(out_dir: Path, sizes=(640, 320)) -> None:
    from ultralytics import YOLO

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for size in sizes:
                made = YOLO("yolov8n.pt").export(format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False)
                dest = out_dir / f"yolov8n_{size}.onnx"
                shutil.move(str(made), dest)
                model = onnx.load(str(dest))
                if model.ir_version > 10:
                    model.ir_version = 10
                    onnx.save(model, str(dest))
                onnx.checker.check_model(onnx.load(str(dest)))
                model = onnx.load(str(dest))
                print(f"{dest.name}: {dest.stat().st_size} bytes, input {_shape(model.graph.input[0])}, "
                      f"output {_shape(model.graph.output[0])}, opset {model.opset_import[0].version}, "
                      f"ir_version {model.ir_version}")
        finally:
            os.chdir(old)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="models/yolo")
    export(Path(ap.parse_args().out_dir))


if __name__ == "__main__":
    main()
