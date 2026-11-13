IRO's Raspberry Pi 5 run (2026-11-13 16:33:31, host iro, Raspberry Pi 5 Model B Rev 1.0, governor ondemand), runs/20261113-163331-vision-bench. Latency is the mean of each run's timed calls at 1 thread; memory is the process's peak RSS (Linux VmHWM); the clock is the ARM clock at the start and end of the timed loop (full speed is 2400 MHz). IRO has no fan and was throttled for most of the run.

**Emotion.** 1 thread, 200 to 3,452 timed calls per run. Accuracy was not measured on the Pi: it is the laptop's, where both answer keys agree (2,114 PrivateTest faces).

| File | Latency (ms) | Memory (MB) | Accuracy (laptop) | Clock (MHz) |
|---|---|---|---|---|
| C1 deepface | 3.97 | 100.9 | 69.5% | 2400 → 2400 |
| C2 FER-Plus | 3.65 | 90.2 | 92.1% | 2400 → 2400 |
| C3 Mini-Xception | 1.59 | 90.2 | 82.7% | 2400 → 2400 |
| C3 int8 | 1.45 | 90.9 | 82.7% | 2400 → 2400 |
| C4 FER+ VGG13 | 59.49 | 159.3 | 87.0% | 2366 → 2400 |
| C4 int8 | 60.19 | 117.3 | 86.9% | 2256 → 2311 |
| C5 MobileNetV3-Small | 5.81 | 99.1 | 84.0% | 2201 → 2311 |
| C5 int8 (the rebuilt copy) | 2.75 | 96.1 | 80.4% | 2311 → 2311 |
| C6 EfficientNet-Lite0 | 20.30 | 110.9 | 82.4% | 2146 → 2256 |
| C6 int8 | 7.48 | 106.5 | 82.1% | 2256 → 2201 |
| C7 MobileFaceNet | 27.92 | 102.0 | 66.9% | 2146 → 2146 |
| C7 int8 | 23.39 | 99.1 | 67.1% | 1500 → 2201 |
| C8 HSEmotion B0 | 83.79 | 136.7 | 69.2% | 2201 → 2201 |

**Face detection.** IRO's frame at 320 px, 1 thread (UltraFace and YOLOv8n-face at their native input, MediaPipe on its own threads), 135 to 832 timed calls per run. Recall was not measured on the Pi: it is the laptop's, over the 3,226 WIDER FACE validation images, for faces 32–64 px wide in IRO's frame.

| File | Latency (ms) | Memory (MB) | Recall (laptop) | Clock (MHz) |
|---|---|---|---|---|
| D1 YuNet @0.7 | 15.33 | 91.0 | 74.4% | 2146 → 2311 |
| D1 YuNet int8 @0.5 | 97.41 | 89.5 | 80.1% | 2146 → 2311 |
| D2 MediaPipe @0.5 | 6.01 | 171.1 | 3.3% | 2146 → 1500 |
| D3 UltraFace @0.7 | 18.65 | 105.8 | 76.9% | 2146 → 2146 |
| D4 RetinaFace @0.7 | 30.08 | 100.8 | 70.1% | 1500 → 2256 |
| D5 YOLOv8n-face @0.5 | 445.09 | 168.7 | 91.5% | 2201 → 2146 |

**Person check.** IRO's 640×480 frame, 1 thread, 125 to 200 timed calls per run. Person found is the Pi's own person phase.

| File | Latency (ms) | Memory (MB) | Person found (RPi 5) | Clock (MHz) |
|---|---|---|---|---|
| YOLOv8n 640, edgewatch's file | 479.42 | 170.4 | 39 of 49 frames (79.6%) | 2201 → 2201 |
| YOLOv8n 640, exported here | 482.62 | 170.0 | 39 of 49 frames (79.6%) | 1500 → 2146 |
| YOLOv8n 320, exported here | 126.58 | 122.3 | 36 of 49 frames (73.5%) | 1500 → 1500 |
