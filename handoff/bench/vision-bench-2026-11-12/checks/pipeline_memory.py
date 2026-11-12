"""One perception process, fresh: IRO's settings + extra overrides + the YOLOv8n 320 person check every 0.5 s on
the faces clip; prints fps and the process's own peak RSS (Windows peak working set, lifetime)."""
import sys
from pathlib import Path
repo = Path(sys.argv[1]); out = Path(sys.argv[2]); config = sys.argv[3]; extra = sys.argv[4:]
sys.path.insert(0, str(repo / "src"))
from edgewatch.bench import vision_e2e
from edgewatch.bench.vision_speed import peak_rss_mb
import psutil
vision_e2e.IRO_SETTINGS.extend(extra)
r = vision_e2e.run_pipeline(repo / config, repo / "data/vision_bench/clips/faces_640x480.mp4", repo, out,
                            max_side=320, person=repo / "models/yolo/yolov8n_320.onnx")
print(f"{config} {' '.join(extra) or '(as configured)'}: {r['frames']} frames, {r['fps']} fps, CPU {r['cpu_pct_mean']}%; "
      f"RSS now {psutil.Process().memory_info().rss / 1e6:.0f} MB, process peak {peak_rss_mb():.0f} MB")
