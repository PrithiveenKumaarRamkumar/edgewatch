# IRO's new vision settings: laptop measurements, 2026-11-27

## Conditions

- Machine: the same laptop as `handoff/bench/vision-bench-2026-11-12/realtime-laptop/` (Intel Core i7-1065G7, 4 cores / 8 logical); Windows power plan Balanced.
- Power: AC, battery 100% before every run.
- Other load over 3 s before each run: 11.9%, 8.1%, 20.6%, 20.6% (rows in the table's order). RAM free: 7.8 to 8.0 GB.
- Background programs still open. The script recorded only their memory: Chrome about 1.08 GB and Edge about 1.00 GB, summed from process RSS (`background_rss_gb` in `results.json`; this counts shared pages twice). The controller also observed by hand with Get-Process, just before the runs, that Chrome was in background mode with 13 processes using about 1.0 GB and Edge about 0.34 GB; the script did not record process counts or mode, so that is a manual observation.
- Versions: Python 3.14.10, onnxruntime 1.31.1, OpenCV 5.0.0, numpy 2.5.4.
- Settings: `configs/iro_fer.yaml` and `configs/iro_deepface.yaml` (YuNet 0.7 at 320 px, 1 OpenCV thread, faces from 34 px, the person check YOLOv8n 320 every 0.5 s in a thread of its own); `camera.realtime_files=true`, `camera.drop_late_frames=true`, `emotion.describe.vlm=none`. No `camera.file_fps` override: each clip plays at its own rate.
- Clips (640x480): `faces` (15 fps, 435 frames) and `eldercare_15fps` (every other frame of the 30 fps eldercare clip, written at 15 fps, so it keeps its 66 s duration, 991 frames). This is what IRO's capped 15 fps live camera delivers. Both are made by `realtime_iro.py` into `data/iro_companion/` (git-ignored).
- Script: `realtime_iro.py`, run from the repo root; raw rows in `results.json`. CPU is the pipeline process's user plus system time (psutil) over the run; camera frames = frames read + dropped frames. It includes decoding and the person-check thread, and leaves out the dashboard's HTTP API.

## Real time, 15 fps

| Profile | Clip | Frames read | Dropped | CPU % (100 = one core) | CPU ms per camera frame | Person calls | Person p50 ms |
|---|---|---|---|---|---|---|---|
| iro_fer | faces | 435 | 0 | 57.1 | 38.04 | 55 | 72.0 |
| iro_fer | eldercare_15fps | 991 | 0 | 41.5 | 27.66 | 124 | 55.4 |
| iro_deepface | faces | 435 | 0 | 50.7 | 33.80 | 55 | 51.8 |
| iro_deepface | eldercare_15fps | 991 | 0 | 40.3 | 26.87 | 124 | 60.8 |

No frame was skipped in any run.

### Against the 2026-11-12 laptop rows (30 fps, YuNet 0.7, 320 px, 1 thread)

From `handoff/bench/vision-bench-2026-11-12/realtime-laptop/report.md` (yunet07_ferplus):

| Clip | Person check | Frames skipped | CPU % | CPU ms per camera frame |
|---|---|---|---|---|
| eldercare, 30 fps | none | 0 | 54 | 17.97 |
| eldercare, 30 fps | in the loop's thread | 67 | 70 | 23.27 |
| faces, 30 fps | none | 0 | 70 | 23.31 |
| faces, 30 fps | in the loop's thread | 15 | 80 | 26.62 |

(The brief quoted 70% / 54% without the check and 80% / 70% with it, 15 / 67 skipped; those are the faces / eldercare rows above.)

What the comparison shows, and what it does not:
- Here the check runs in a thread of its own, and no frame was skipped at 15 fps; the old runs, at 30 fps with the check in the loop's thread, skipped 15 and 67. The two differ in frame rate and thread, so this does not isolate either one.
- CPU % of a core is lower at 15 fps (40 to 57% against 54 to 80%), as half as many frames arrive. CPU ms per camera frame is higher here (27 to 38 against 18 to 27), but the setups differ (the person check on all the time, the eldercare clip a different frame sequence), so I do not claim a cause.
- iro_fer used more CPU than iro_deepface on the faces clip (57.1 against 50.7%); on the eldercare clip they are within 1.2 points. The other-load figures before the runs differed (11.9 against 20.6%), and each row is one run, so I make no claim about which emotion model costs more.

## `laya-bench` with the IRO profiles

Full report: `laya-bench-report.md` (run 2026-11-27 22:33, `--video handoff/assets/faces_test.mp4`, Laya laya-en-int8).

| | Laya p50 / p95 ms | Situations | Played / waited / dropped |
|---|---|---|---|
| deepface | 1018 / 1060 | arrived 3, sad 1 | 4 / 0 / 0 |
| fer | 1119 / 1121 | arrived 2, watching 1 | 1 / 1 / 1 |

Against the earlier 2026-11-27 run (Laya p50 787 / 798 ms; deepface arrived 2, sad 1, angry 1; fer arrived 2, watching 1):
- Laya here was slower, 1018 / 1119 ms against 787 / 798 ms. I did not find why. `laya-bench` recorded no conditions of its own (power, load or RAM); the Chrome and Edge memory and the 8 to 21% other-load readings above were taken before the `realtime_iro.py` runs and may not describe it. The earlier run's model and conditions are not recorded here either, so the difference may be the model, load or both.
- The deepface situations differ: here arrived 3 and sad 1, with no angry; the earlier run had arrived 2, sad 1 and angry 1. The fer situations match (arrived 2, watching 1). With one run each, I do not know whether the difference is noise or the settings.
- In the fer run the 25.2 s arrival was dropped as stale (that face had left). Laya's 1.1 s latency plausibly contributed, but no measurement here shows the cause.

## What these runs cannot show

- Content timing and accuracy: the clips have few faces and no ground truth here, so these are cost numbers, not accuracy.
- The real camera: lens, exposure, mounting and the live capture path. The camera was never opened. The files play as a camera at 15 fps would deliver them.
- The Pi 5: this is a laptop i7 at one power plan; the Pi numbers are separate.
- Repeatability: one run per row, with other programs open; the spread between runs was not measured.
- The `laya-bench` run covers the faces clip only, one run per profile.
