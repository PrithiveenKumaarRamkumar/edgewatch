"""Time N training batches of scripts/train_fer_cnn.py per arch at 112 px, to project an epoch before the full run."""
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

repo = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
sys.path.insert(0, str(repo / "scripts"))
import train_fer_cnn as t  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
xt, yt, xv, yv = t.load_splits(repo / "data" / "vision_bench" / "fer2013.npz")
args = SimpleNamespace(batch=128, threads=4)
for arch in sys.argv[3:] or t.ARCHS:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    wrapper = t.make_wrapper(arch, t.build_model(arch))
    opt = torch.optim.AdamW(wrapper.parameters(), lr=1e-3, weight_decay=0.05)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    t.train_epoch(wrapper, opt, loss_fn, xt, yt, args, 112, gen, 3)  # warm-up
    t0 = time.perf_counter()
    t.train_epoch(wrapper, opt, loss_fn, xt, yt, args, 112, gen, n)
    per = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    t.evaluate(wrapper, xv, yv, 112, 128, 10)
    ev = (time.perf_counter() - t0) / 10 * math.ceil(len(xv) / 128)
    nb = math.ceil(len(xt) / 128)
    epoch_min = (per * nb + ev) / 60
    print(f"{arch}: {per:.2f} s/batch over {n} batches, eval ~{ev:.0f} s; projected epoch {epoch_min:.1f} min "
          f"({nb} batches); limit 30.0 min; planned epochs ~{min(30, max(1, math.floor(90 / epoch_min)))}", flush=True)
