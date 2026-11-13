# The vision benchmark's setup on IRO (2026-11-13)

How the benchmark was set up on IRO's Pi 5, in `~/pi_prithiveen/vision-bench/`, following the user's rules on IRO:
develop only in `~/pi_prithiveen`, and no git there. **Nothing here is a benchmark result.** The smoke test ran
loops of 1–5 s only to check that each kind of model runs.

## What is on IRO

- **`edgewatch/`** holds `src/`, `configs/`, `pyproject.toml` and `README.md` from `iro-vision-bench` at 04dc88b,
  sent from the laptop as a `git archive`. Alongside them, from the laptop:
  - `models/emotion/`, all 23 files;
  - `models/yolo/`, all three files (`yolov8n.onnx` is `yolov8n_hailo_640`);
  - `data/vision_bench/clips/`, `data/vision_bench/speed/` and `data/demo/`.
  - [`assets.sha256`](assets.sha256) lists those 82 files, and every one matched on IRO.
  - WIDER (707 MB) was not copied. IRO's OpenCV is the laptop's (5.0.0.93), so the `detectors` phase need not
    rerun.
- **`.venv/`** (535 MB) was built by [`install.sh`](install.sh), then [`install-2.sh`](install-2.sh), with pip's
  cache in `.pip-cache/` (164 MB). [`pip-freeze.txt`](pip-freeze.txt) lists it: Python 3.13.5, numpy 2.5.4,
  opencv-python-headless 5.0.0.93, onnxruntime 1.31.1, mediapipe 1.2.2 (`--no-deps`) and matplotlib 3.11.2. All are
  pip's aarch64 wheels; nothing was compiled.
- **[`smoke.sh`](smoke.sh) and [`power-log.sh`](power-log.sh)**, with their logs.

The files came over in pieces of about 60 MB at about 2 MB/s (`scp -l 16000`). The phone hotspot reset one
transfer, but IRO stayed up, and the piece was sent again.

## Two gaps in the runbook (section 5 of `docs/VISION_BENCH.md`)

- **`models/yolo/yolov8n.onnx` is needed too.** It is `yolov8n_hailo_640`, the person phase's first model, and
  the runbook's copy list names only the 640 and 320 exports.
- **`matplotlib` is needed.** mediapipe 1.2.2 imports it when it loads, so `import mediapipe` fails without it.
  The laptop setup in `handoff/README.md` installs it, but the runbook's Pi command left it out. mediapipe's
  `opencv-contrib-python` and `sounddevice` stay out on purpose; it loads without them.

Fix the runbook when the Pi's results are committed.

## The smoke test

[`smoke.sh`](smoke.sh) ran on 2026-11-13 at 16:21, taking 11.8 s. It timed one model of each kind at 1 thread,
with 5 warm-up calls and loops of at least 20 calls, 1–5 s long:

| Model | p50 | Calls | Peak RSS |
|---|---|---|---|
| FER-Plus | 3.64 ms | 273 | 90 MB |
| YuNet, 320 px | 12.54 ms | 80 | 91 MB |
| MediaPipe, 320 px (its own threads) | 4.84 ms | 206 | 171 MB |
| YOLOv8n 320 | 95.95 ms | 20 | 121 MB |

- **Conditions:** IRO otherwise idle (0.3% CPU), governor `ondemand`, 62 °C and no throttle flag at the start, on
  the phone charger.
- These loops are too short to compare with the laptop's. Results are in [`smoke/`](smoke/).
- The first try failed only on MediaPipe, before `matplotlib` was added.

## Power and heat

[`power-2026-11-13.log`](power-2026-11-13.log) took a sample every second from 16:06 to 16:22: time, the 5 V
input, the throttle flags and the SoC temperature.

- **Idle:** 5.02–5.04 V and 55–62 °C.
- **During the two smoke tests:** the input fell to 4.80 V and then 4.76 V. Within 4–8 s the SoC went from about
  66 °C to 77 °C, and then to 81 °C.
  - At 80.7 °C the soft temperature limit flag set (`0x80000`). It stays set until a reboot.
- **No fan, no 5 A supply:** IRO has no cooling-fan device, and the firmware sees no 5 A supply
  (`usb_max_current_enable=0`).
- **So:** the full run (about 1.5–2 h, 4-thread rows included) would run throttled, and the input may sag further.
  The runbook asks for the official 27 W supply and an active cooler.
- **Reboot IRO before the full run.** Its throttle flags then start clear, and an episode during the run shows.

## The full run, when the user says go

```bash
cd ~/pi_prithiveen/vision-bench/edgewatch
setsid nohup ../power-log.sh 9000 > ../power-run.log 2>&1 < /dev/null &
setsid nohup ../.venv/bin/python -m edgewatch bench vision --bench configs/bench_vision.yaml --bench-set "vision.phases=[speed,person,e2e,report]" > ../run.log 2>&1 < /dev/null &
```

- **Detaching:** IRO has no tmux. `setsid nohup` keeps the run going if SSH drops, which the phone hotspot does.
- **Watching and collecting:** follow `../run.log`. The results land in `runs/<stamp>-vision-bench/`; fetch that
  folder back with tar over SSH.
- **IRO's own programs:** `~/pi`'s teleop and companion must not run meanwhile, because they need the same CPU and,
  for the camera feed, the same port.
