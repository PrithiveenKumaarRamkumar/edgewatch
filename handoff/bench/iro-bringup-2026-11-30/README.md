# IRO bring-up on the robot: the demo and step D (2026-11-30)

These are the first runs of edgewatch and the body service on IRO itself. They followed
`handoff/iro-bringup-runbook.md`, with the user's go given at the step-9 stop ("6.a"). The decisions taken along the way
are in `handoff/iro-bringup-rulings.md`, "On IRO".

## Conditions

- **IRO:**
  - Raspberry Pi 5 Model B Rev 1.0, 4 GB, Debian 13 (trixie), kernel 6.18.50, Python 3.13.5;
  - **no cooler**, and a **phone charger** for power (`EXT5V_V` 5.03-5.04 V before each run);
  - in a lab, well lit by lamps.
- **The camera:**
  - the Arducam OV9782 USB camera on IRO's head;
  - the head was lifted to 90 %, `teleop.py`'s rest height, so the camera cleared the shell;
  - read back by edgewatch as **V4L2, MJPG, 640x480, driver 30 fps**, which `camera.enforce_fps` caps to 15 fps
    (D22).
- **The software:**
  - edgewatch `configs/iro_fer.yaml`: YuNet 0.7 at 320 px, FER-Plus, 1 OpenCV thread, faces from 34 px, the
    YOLOv8n 320 person check in its own thread, voice off;
  - commit `94a560b` on `iro-companion`;
  - the body on the real `pi` backend (`~/pi_prithiveen`), with the mics off, no agent, and Laya int8 on 2 threads.
- **How the runs were measured:** `python -m iro acceptance`. It polls `/state` twice a second, scores what follows a
  20 s warm-up, stops at 85 °C, and uses a backstop timer. Each run's report is its `README.md`.

## The demo: edgewatch alone (`demo-perception/`)

21:49:02-21:52:24 UTC; 180 s scored after the 20 s warm-up.

**Result: PASS.** Every criterion passed, with a normal end.

| | Measured | Criterion |
|---|---|---|
| Delivered fps | 15.00 | 15 ± 10% |
| Frame age p50 / p95 / max | 0.051 / 0.080 / 0.116 s | p95 under 0.2 s |
| Person-result age p95 / max | 0.59 / 0.62 s | at most 1.0 s |
| Frames lost (`late`) / dropped | 0 / 0 | 0 |
| Restarts | 0 | 0 |

- **edgewatch (`iro-perception`, the whole cgroup):** 48% of a core; peak memory 159 MB (summed VmRSS, sampled).
- **Thermal:** 54.0 °C at the start, then a max of 72.7 °C and a mean of 67.2 °C. The ARM clock ran at 1700 MHz at
  its lowest and 2341 MHz on average, and no throttle flag was raised during the run.
- **What edgewatch saw** (`edgewatch-runs/20261130-164902-emotion/`):
  - 10 faces entered and 9 left, across 9 face tracks;
  - 152 emotion readings: 144 neutral, 3 surprise, and 5 not yet settled;
  - 9 emotion changes;
  - 337 person-check calls, with 0 errors.
- **Capped frames:** 3,044. The camera gives 30 fps, and the cap keeps every other frame.

## Step D: edgewatch with the body and Laya (`acceptance-1/`)

21:53:08-21:55:36 UTC; 120 s scored after the 20 s warm-up. While the body ran, it:
- moved IRO's eyes, turned its head and played its sounds;
- never used the wheels or the mics.

When it started, its Director re-homed the head (down, then up to 90 %) within the warm-up.

**Result: PASS.** Every criterion passed, with a normal end.

| | Measured | Criterion |
|---|---|---|
| Delivered fps | 15.00 | 15 ± 10% |
| Frame age p50 / p95 / max | 0.051 / 0.101 / 0.104 s | p95 under 0.2 s |
| Person-result age p95 / max | 0.60 / 0.66 s | at most 1.0 s |
| Frames lost (`late`) / dropped | 0 / 0 | 0 |
| Restarts | 0 | 0 |

- **Laya was ready** 13.5 s after the eyes first answered.
- **The body (`iro-body`, its whole cgroup, Laya's process included):** 15% of a core; peak memory 1,078 MB (summed
  VmRSS, sampled), most of it Laya's 0.78 GB int8 model.
- **edgewatch:** 51% of a core; 159 MB.
- **Thermal:**
  - 61.7 °C at the start, then a max of 80.4 °C and a mean of 73.9 °C;
  - the Pi 5's **soft temperature limit was reached** (throttle flag `0x80000`);
  - the ARM clock ran at 1700 MHz at its lowest and 2352 MHz on average.

  The 85 °C guard never fired.
- **Laya's decisions** (`decisions-step-d.jsonl`, 9 in about 95 s):
  - someone arrived, four times: IRO played `hello` at level 1. Each time Laya was unsure (its top answer, "happy",
    was at 35-37 %), so the reflex table chose;
  - a surprised face: IRO played `surprised` at level 1;
  - someone watching with a neutral face, three times: IRO waited. Laya was unsure ("listen" at 25-28 %);
  - the person left: IRO waited. Laya was unsure ("bye" at 43 %).

## What these runs show, and what they don't

- **On IRO's own hardware, with its own camera, the agreed vision settings meet every proposed criterion.** That is
  true for edgewatch alone and with the body and Laya.
- **The camera needed MJPG.** At 640x480 it offers no other format, and without MJPG OpenCV fell back to 1280x720
  YUYV at 10 fps. The profile now asks for MJPG, and every report records the mode the camera actually gave.
- **Without a cooler, IRO reached the soft temperature limit within 2 minutes** of edgewatch, the body and Laya
  together. The 30-minute acceptance run waits for the cooler, as planned.
- **Laya, zero-shot, was rarely confident** (25-43 % against a 45 % threshold), so the reflex table chose most scenes.
  This is the known limit (`CLAUDE.md`, and the decider's design). Better situations or a fine-tuned Laya would change
  it.
- **Not measured:**
  - whether head tracking turned the right way, since `tracking.head_sign` and `look_sign` are uncalibrated;
  - how the scenes looked and sounded to the people there;
  - anything with the mics;
  - runs longer than 3 minutes.

## Files

- **`demo-perception/` and `acceptance-1/`:** each run's `README.md`, `report.json`, `samples.jsonl` (`/state` twice a
  second) and `sensors.jsonl` (temperature, clock, flags, and the units' CPU and memory once a second).
- **`edgewatch-runs/`:** edgewatch's own logs for the two runs (`events.jsonl`, `emotions.jsonl`, `perf.jsonl`). They
  hold no images.
- **`decisions-step-d.jsonl`:** the body's decision log from step D.
- **`logs/`:** the runbook's steps as they printed on the laptop:
  - the survey;
  - git and the model copy;
  - the installer;
  - both `iro doctor` runs;
  - the camera's modes and probes;
  - the head lift and tuck;
  - the two acceptance runs.
