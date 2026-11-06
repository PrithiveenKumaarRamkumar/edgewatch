"""A small labelled set from the VisionLearning_Project.mp4 demo (a staged fall, a get-up, a sit-down).

The demo is a phone screen recording: the camera feed occupies rows 70..476 of the 720x1280
frame, the rest is the original system's dashboard. Ground truth was measured frame by frame
(silhouette tracking at 30 fps): descent 16.90-17.60 s, get-up 40.6-43.2 s, sit-down 59.1-60.5 s.
Only stretches without burned-in captions, fast-forward or camera motion are used, so no text in
the image can give the answer away: 6.0-19.6 s, 39.4-45.3 s and 50.8-64.2 s. (edgewatch's own
camera-motion check found the camera still settling until about 5.6 s.)

This is a smoke-test set (one actor, a choreographed fall, one room). Benchmark on footage from
your own camera before drawing conclusions (docs/EXPERIMENT.md).
"""
from __future__ import annotations

import json
from pathlib import Path

CROP = (70, 476)  # rows of the camera feed in the screen recording

STANDING = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 16.5,
            43.6, 44.2, 44.8, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0, 57.0, 58.0, 58.6]
LYING = [18.7, 19.1, 19.5, 39.5, 39.9, 40.3]
SITTING_FLOOR = [41.4, 41.8, 61.0, 61.5, 62.0, 62.5, 63.0, 63.5, 64.0]
KNEELING = [42.1, 42.3]

# (id, frame times, event time, labels, context)
EVENTS = [
    ("fall", [16.2, 17.2, 18.7], 17.6,
     {"person_present": True, "on_floor": True, "posture": "lying", "fell": True},
     "Detector: person track 1 went down. The top of the body dropped 66% of standing height in 0.70s "
     "(from -0.7s to +0.0s). Box now wider than tall (w/h 1.29), 30% of standing height."),
    ("sit-down", [58.8, 59.9, 61.5], 60.5,
     {"person_present": True, "on_floor": True, "posture": "sitting", "fell": False, "descent": "controlled"},
     "Detector: person track 1 went down. The top of the body dropped 48% of standing height in 1.30s "
     "(from -1.3s to +0.0s). Box now taller than wide (w/h 0.71), 56% of standing height."),
    ("get-up", [40.3, 42.2, 43.8], 43.2,
     {"person_present": True, "on_floor": False, "posture": "standing"},
     "Detector: person track 1 got back up after being low for 37s; height back to 100% of standing height."),
    ("walking", [9.0, 10.0, 11.0], 11.0,
     {"person_present": True, "on_floor": False, "posture": "standing", "fell": False, "descent": "none"}, None),
    ("ball", [13.0, 14.0, 15.0], 15.0,
     {"person_present": True, "on_floor": False, "posture": "standing", "fell": False, "descent": "none"}, None),
    ("lying-still", [39.5, 39.9, 40.3], 40.3,
     {"person_present": True, "on_floor": True, "posture": "lying"}, None),
    ("standing-after", [43.6, 44.2, 44.8], 44.8,
     {"person_present": True, "on_floor": False, "posture": "standing"}, None),
    ("sitting-still", [62.0, 63.0, 64.0], 64.0,
     {"person_present": True, "on_floor": True, "posture": "sitting", "fell": False}, None),
]

CLIPS = [
    ("fall", 6.0, 19.6, [{"type": "fall", "t_start": 16.90, "t_end": 17.60}], True),
    ("getup", 39.4, 45.3, [{"type": "get_up", "t_start": 40.6, "t_end": 43.2}], None),
    ("sit", 50.8, 64.2, [{"type": "sit_down", "t_start": 59.1, "t_end": 60.5}], False),
]


def build(settings, video: Path, out: Path) -> Path:
    import cv2

    if not video.exists():
        raise FileNotFoundError(f"{video} not found (pass --video)")
    out = settings.path(out) if not out.is_absolute() else out
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def grab(t: float):
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read {video} at {t}s")
        return img[CROP[0]:CROP[1]]

    def save(t: float) -> str:
        name = f"frames/t{t:06.2f}.jpg"
        if not (out / name).exists():
            cv2.imwrite(str(out / name), grab(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return name

    rows = []
    for label, posture, floor in ((STANDING, "standing", False), (LYING, "lying", True),
                                  (SITTING_FLOOR, "sitting", True), (KNEELING, "kneeling", None)):
        for t in label:
            labels = {"person_present": True, "posture": posture}
            if floor is not None:
                labels["on_floor"] = floor
            rows.append({"id": f"{posture}-{t:05.1f}", "images": [save(t)], "times": [0.0], "labels": labels,
                         "tags": ["single", posture]})
    for sid, times, t_ev, labels, ctx in EVENTS:
        r = {"id": sid, "images": [save(t) for t in times], "times": [round(t - t_ev, 2) for t in times],
             "labels": labels, "tags": ["event"]}
        if ctx:
            r["context"] = ctx
        rows.append(r)
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        f.write("# Labelled from VisionLearning_Project.mp4 (staged demo). See edgewatch/demo_set.py.\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")

    clip_rows = []
    for cid, t0, t1, events, expect in CLIPS:
        path = out / "clips" / f"{cid}.mp4"
        h, w = CROP[1] - CROP[0], int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("OpenCV cannot write mp4v here")
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t0 * fps))
        for _ in range(round((t1 - t0) * fps)):
            ok, img = cap.read()
            if not ok:
                break
            writer.write(img[CROP[0]:CROP[1]])
        writer.release()
        clip_rows.append({"id": cid, "video": f"clips/{cid}.mp4", "source_offset_s": t0,
                          "events": [{**e, "t_start": round(e["t_start"] - t0, 2), "t_end": round(e["t_end"] - t0, 2)}
                                     for e in events], "expect_incident": expect})
    with open(out / "clips.jsonl", "w", encoding="utf-8") as f:
        for r in clip_rows:
            f.write(json.dumps(r) + "\n")
    cap.release()
    print(f"{len(rows)} samples ({sum(1 for r in rows if 'event' in r['tags'])} multi-frame events), "
          f"{len(clip_rows)} clips -> {out}")
    return out
