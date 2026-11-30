# IRO acceptance run

Result: PASS (return code 0), 120 s scored

Conditions

- Started: 2026-11-30 22:12:54
- Warm-up (not scored): 20 s, then 120 s scored (planned)
- Units asked for: iro-perception, iro-body; started by this run
- Times (t) count from the first /state answer (the start of the warm-up); the scored part starts at t = 20 s
- Guard: stop at 85.0 C, checked every second
- Poll rate: asked 2.0 Hz, got 2.00 Hz, 0 missed polls
- Edgewatch: http://127.0.0.1:8765
- Target fps: 15
- Note: step D, second run; no cooler; phone charger (EXT5V 5.04 V); lab, well lit with lamps; head lifted to 90% before; the body re-homes the head at its start

Before the start

- Temperature 65.0 C, ARM clock 2400 MHz
- Throttle flags: 0x80000 (soft temperature limit has occurred)
- EXT5V_V: 5.02 V
- Units before: iro-perception inactive, iro-body inactive, iro-agent inactive
- Source: opencv:/dev/v4l/by-id/usb-Arducam_Technology_Co.__Ltd._Arducam_OV9782_USB_Camera_UC852-video-index0; detector yunet; classifier fer-plus (onnx); VLM None
- Camera, as read back: V4L2 MJPG 640x480, driver 30.0 fps; picture [640, 480]
- Profile: not in /state (see IRO_EMOTION_CONFIG in ~/.config/iro/iro.env)

What happened

- Ended by: the end of the run
- Units started by this run: iro-perception, iro-body
- Units stopped by this run: iro-body (confirmed), iro-perception (confirmed)
- Backstop timer: armed (iro-acceptance-backstop-6858.timer, 350 s); cancelled
- Backstop timers left by earlier runs, dealt with before the start: none
- Decider (Laya) ready: 13.5 s after the eyes answered

Criteria (per criterion; the result above also needs a normal end)

- pass: delivered fps 15.00 (target +-10%)
- pass: frame age p95 0.087 s (under 0.2)
- pass: person age max 0.63 s (at most 1.0)
- pass: frames lost 0 by `late` (none)
- pass: no restarts 0 seen

Other numbers

- Frame age p50 0.049 s, max 0.096 s
- Frame age means: frame age is now_wall - frame_wall: from when edgewatch read the frame from the camera to the /state answer, so it includes the processing. Time the frame waited in the camera's V4L2 buffer before that read is not counted, so the real age is larger
- Person age p95 0.60 s, polls that saw an error 0, calls 224
- Capped frames 2028; dropped 0; late 0
- Late means: a late frame arrived more than 1.5 frame periods after the previous one, whether the camera or the processing was slow: read it beside fps and capped
- Temperature max 83.2 C, mean 75.9 C (whole run max 83.2 C)
- ARM clock min 1700 MHz, mean 2368 MHz
- Throttle flags new during the run: 0x8 (soft temperature limit)
- iro-body (whole unit (cgroup)): CPU 15% of a core; peak memory: summed VmRSS (sampled peak) 1095 MB
- iro-perception (whole unit (cgroup)): CPU 52% of a core; peak memory: summed VmRSS (sampled peak) 159 MB
