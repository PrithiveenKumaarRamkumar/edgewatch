"""Fine-tune MobileNetV3-Small or EfficientNet-Lite0 (ImageNet weights) on FER2013 for the vision benchmark's C5 / C6,
and export the best-PublicTest state to ONNX. No reputable FER2013-trained weights of either exist, so they are
trained here, on the same data as the other candidates.

Runs in .venv-torch (torch, torchvision, timm, onnx), from the repo root; it reads the npz with numpy only:
    tpy scripts/train_fer_cnn.py --arch mobilenetv3_small --out models/emotion/mobilenetv3_small_fer2013.onnx
    tpy scripts/train_fer_cnn.py --arch efficientnet_lite0 --out models/emotion/efficientnet_lite0_fer2013.onnx
    tpy scripts/train_fer_cnn.py --arch mobilenetv3_small --smoke --out runs/smoke_mnv3.onnx   # 1 epoch, 4 batches, 64 px

Data: data/vision_bench/fer2013.npz. "Training" rows train and "PublicTest" rows pick the checkpoint (the best
PublicTest accuracy). The "PrivateTest" rows are never read here: the benchmark scores them once.
Input: the 48x48 grey face, resized to --size (bilinear), repeated to 3 channels, then normalised (ImageNet mean/std
for MobileNetV3; mean = std = 0.5 for EfficientNet-Lite0). Augmentation: RandomResizedCrop(size, scale 0.8-1.0),
a horizontal flip and +-10 degrees of rotation, done as one random affine resample per face.
Schedule: AdamW with cosine decay over the planned epochs, min(30, max(1, floor(max_minutes / first_epoch_minutes)));
the first epoch runs at the base learning rate and sets the plan. If it takes more than max_minutes / 3 the script
stops (exit 3) and tells the operator to rerun with --size 96.
Writes the ONNX (input `input` (n, 3, size, size), output `logits` (n, 7) in EMOTIONS order; opset 17, ir_version 10)
and <out stem>.json beside it. The graph is the bare backbone: its input is already normalised, x / 255 then
(x - mean) / std per channel, which is what the catalog spec feeds it (catalog.py: scale 1/255, mean, std). The
normalisation lives only in the training wrapper, so it is applied once. The sidecar records the best PublicTest
accuracy and the number of PublicTest rows it was measured on (all of them; the first SMOKE_BATCHES batches with
--smoke), which `python -m edgewatch.emotion.quantize` checks the exported graph against before quantizing it.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARCHS = ("mobilenetv3_small", "efficientnet_lite0")
NORM = {  # (mean, std) per channel
    "mobilenetv3_small": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_lite0": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
MAX_EPOCHS = 30
SMOKE_SIZE, SMOKE_BATCHES = 64, 4


def load_splits(path: Path):
    """(train x, train y, PublicTest x, PublicTest y): x float32 (n, 1, 48, 48) in [0, 1], y int64. Only the
    "Training" and "PublicTest" rows are selected; PrivateTest is dropped before anything is built from it."""
    import torch

    with np.load(path) as z:
        usage, pixels, labels = z["usage"], z["pixels"], z["fer_label"]
        out = []
        for name in ("Training", "PublicTest"):
            rows = np.flatnonzero(usage == name)
            out += [torch.from_numpy(pixels[rows].astype(np.float32) / 255.0).unsqueeze(1),
                    torch.from_numpy(labels[rows].astype(np.int64))]
    return tuple(out)


def build_model(arch: str):
    if arch == "mobilenetv3_small":
        from torch import nn
        from torchvision.models import mobilenet_v3_small

        model = mobilenet_v3_small(weights="IMAGENET1K_V1")
        model.classifier[3] = nn.Linear(1024, 7)
        return model
    import timm

    return timm.create_model("tf_efficientnet_lite0.in1k", pretrained=True, num_classes=7)


def make_wrapper(arch: str, model):
    import torch
    from torch import nn

    mean, std = NORM[arch]

    class Wrapper(nn.Module):
        """(n, 3, size, size) in [0, 1] -> logits, for training and the PublicTest evaluation. Only the backbone
        (self.model) is exported: the catalog spec normalises its input, so the normalisation is not in the graph."""

        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

        def forward(self, x):
            return self.model((x - self.mean) / self.std)

    return Wrapper()


def resize(x, size: int):
    """(n, 1, 48, 48) -> (n, 3, size, size), bilinear, the grey repeated to 3 channels."""
    import torch.nn.functional as F

    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)


def augment(x, size: int, gen):
    """RandomResizedCrop(scale 0.8-1, ratio 3/4-4/3) + horizontal flip + rotation within +-10 degrees, as one affine
    resample per face: (n, 1, 48, 48) -> (n, 3, size, size)."""
    import torch
    import torch.nn.functional as F

    n = x.shape[0]
    u = lambda lo, hi: torch.empty(n).uniform_(lo, hi, generator=gen)  # noqa: E731
    area, log_ratio = u(0.8, 1.0), u(math.log(3 / 4), math.log(4 / 3))
    ratio = torch.exp(log_ratio)
    w = torch.sqrt(area * ratio).clamp(max=1.0)  # crop width / height as fractions of the face
    h = torch.sqrt(area / ratio).clamp(max=1.0)
    cx, cy = (1 - w) * u(-1, 1), (1 - h) * u(-1, 1)  # the crop stays inside the face
    flip = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    angle = u(-10.0, 10.0) * math.pi / 180
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.stack([torch.stack([cos * w * flip, -sin * h, cx], 1),
                         torch.stack([sin * w * flip, cos * h, cy], 1)], 1)
    grid = F.affine_grid(theta, (n, 1, size, size), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.repeat(1, 3, 1, 1)


def evaluate(wrapper, x, y, size: int, batch: int, max_batches: int | None = None) -> tuple[float, int]:
    """(accuracy, rows) over x, y: every row, or the first max_batches batches if given."""
    import torch

    wrapper.eval()
    right = total = 0
    with torch.no_grad():
        for i, s in enumerate(range(0, len(x), batch)):
            if max_batches is not None and i >= max_batches:
                break
            logits = wrapper(resize(x[s:s + batch], size))
            right += int((logits.argmax(1) == y[s:s + batch]).sum())
            total += len(y[s:s + batch])
    return right / total, total


def train_epoch(wrapper, opt, loss_fn, x, y, args, size, gen, max_batches: int | None = None) -> float:
    """One pass over the shuffled training rows (the first max_batches batches if given); mean loss."""
    import torch

    wrapper.train()
    order = torch.randperm(len(x), generator=gen)
    total, count = 0.0, 0
    for i, s in enumerate(range(0, len(x), args.batch)):
        if max_batches is not None and i >= max_batches:
            break
        idx = order[s:s + args.batch]
        loss = loss_fn(wrapper(augment(x[idx], size, gen)), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total, count = total + loss.item(), count + 1
    return total / count


def cosine_lr(base: float, epoch: int, planned: int) -> float:
    return 0.5 * base * (1 + math.cos(math.pi * epoch / planned))


def export(model, out: Path, size: int) -> None:
    """The bare backbone as ONNX at `out` (its input already normalised): opset 17, a dynamic batch, ir_version 10."""
    from edgewatch import winrt

    winrt.ensure_msvc_runtime(ROOT / "models" / "runtime")  # before onnx loads (old VC++ runtimes)
    import onnx
    import torch

    model.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, (torch.zeros(1, 3, size, size),), str(out), input_names=["input"],
                          output_names=["logits"], dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
                          opset_version=17, dynamo=False)
    m = onnx.load(str(out))
    m.ir_version = 10  # what onnxruntime 1.31 reads (onnx 1.23 writes 14)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "vision_bench" / "fer2013.npz")
    ap.add_argument("--out", type=Path, default=None, help="default models/emotion/<arch>_fer2013.onnx")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=90)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help=f"1 epoch of {SMOKE_BATCHES} batches at {SMOKE_SIZE} px")
    args = ap.parse_args(argv)
    out = args.out or ROOT / "models" / "emotion" / f"{args.arch}_fer2013.onnx"
    size = SMOKE_SIZE if args.smoke else args.size
    cap = SMOKE_BATCHES if args.smoke else None

    import timm
    import torch
    import torchvision

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    xt, yt, xv, yv = load_splits(args.data)
    print(f"{args.arch}: {len(xt)} training rows, {len(xv)} PublicTest rows, {size} px, batch {args.batch}, "
          f"{args.threads} threads")
    wrapper = make_wrapper(args.arch, build_model(args.arch))
    opt = torch.optim.AdamW(wrapper.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    start = time.perf_counter()
    best_acc, best_state, planned, epoch, first_minutes = -1.0, None, 1, 0, 0.0
    while epoch < planned:
        if epoch > 0:
            for g in opt.param_groups:
                g["lr"] = cosine_lr(args.lr, epoch, planned)
        t0 = time.perf_counter()
        loss = train_epoch(wrapper, opt, loss_fn, xt, yt, args, size, gen, cap)
        train_s = time.perf_counter() - t0
        acc, val_rows = evaluate(wrapper, xv, yv, size, args.batch, cap)
        if epoch == 0:
            first_minutes = (time.perf_counter() - t0) / 60
            nb = cap or math.ceil(len(xt) / args.batch)
            print(f"first epoch: {first_minutes:.2f} min ({train_s / nb:.2f} s per training batch of up to "
                  f"{args.batch}, {nb} batches)")
            if args.smoke:
                planned = 1
            elif first_minutes > args.max_minutes / 3:
                print(f"One epoch takes {first_minutes:.1f} min, more than max_minutes/3 = {args.max_minutes / 3:.1f}. "
                      f"Rerun with --size 96 (the design's fallback), and record size_px 96 in the catalog spec.")
                return 3
            else:
                planned = min(MAX_EPOCHS, max(1, math.floor(args.max_minutes / first_minutes)))
            print(f"planned epochs {planned}")
        epoch += 1
        mark = ""
        if acc > best_acc:
            best_acc, best_state, mark = acc, copy.deepcopy(wrapper.state_dict()), " *best"
        print(f"epoch {epoch}/{planned} loss {loss:.4f} PublicTest acc {acc:.4f} "
              f"elapsed {(time.perf_counter() - start) / 60:.1f} min{mark}")
    minutes = (time.perf_counter() - start) / 60

    wrapper.load_state_dict(best_state)
    export(wrapper.model, out, size)  # the bare backbone: the catalog spec normalises its input
    sidecar = out.with_suffix(".json")
    mean, std = NORM[args.arch]
    sidecar.write_text(json.dumps({"arch": args.arch, "size_px": size, "epochs": epoch, "minutes": round(minutes, 2),
                                   "best_publictest_acc": round(best_acc, 4), "publictest_rows": val_rows,
                                   "smoke": bool(args.smoke), "input": "x/255, then (x - mean)/std per channel",
                                   "mean": list(mean), "std": list(std), "seed": args.seed,
                                   "torch": torch.__version__, "torchvision": torchvision.__version__,
                                   "timm": timm.__version__}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size:,} bytes) and {sidecar.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
