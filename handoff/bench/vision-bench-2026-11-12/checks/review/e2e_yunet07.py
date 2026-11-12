"""IRO's settings, FER-Plus with YuNet at 0.7 (not in the benchmark's e2e table), 2 vs 1 OpenCV threads; logs to the
scratchpad. Prints fps, CPU % (100 = one logical CPU), CPU-ms per frame and the face tracks that entered."""
import json
import sys
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from edgewatch.bench import vision_e2e  # noqa: E402

base = list(vision_e2e.IRO_SETTINGS)
for clip in ("eldercare_640x480.mp4", "faces_640x480.mp4"):
    for threads in (2, 1):
        vision_e2e.IRO_SETTINGS[:] = base + ["emotion.detector=yunet", "emotion.score_threshold=0.7",
                                              f"emotion.opencv_threads={threads}"]
        d = out / f"yunet07-{Path(clip).stem}-t{threads}"
        r = vision_e2e.run_pipeline(repo / "configs/emotion_fer.yaml", repo / "data/vision_bench/clips" / clip, repo, d,
                                    max_side=320)
        entered = sum(1 for line in open(d / "events.jsonl") if '"face_entered"' in line)
        print(f"{clip} opencv_threads={threads}: {r['frames']} frames, {r['fps']} fps, CPU {r['cpu_pct_mean']}%, "
              f"{r['cpu_pct_mean'] * 10 / r['fps']:.1f} CPU-ms/frame, detector p50 {r['detector_ms'].get('p50', 0):.2f} ms, "
              f"tracks entered {entered}, loop {json.dumps({k: r['loop'][k] for k in ('on_ac', 'other_cpu_pct')})}",
              flush=True)
