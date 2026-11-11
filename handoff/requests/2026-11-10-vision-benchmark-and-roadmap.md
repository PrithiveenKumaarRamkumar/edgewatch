# The user's requests behind the vision benchmark (2026-11-10)

Copied word for word from the chat on the second laptop, so a session on another machine can read
them. Only the chat tool's paste markers were removed, and the local path of the architecture PDF was
shortened. The design built from these is
[`docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md`](../../docs/superpowers/specs/2026-11-10-iro-vision-benchmark-design.md).

## 1. First request (about 21:00 on 2026-11-10)

The user wrote:

> Create a new branch to implement a facial emotion recognition model on iro's raspberry pi 5. Compare these model performance and give an indicative benchmark in terms of accuracy and latency with /codex:adversarial-review

They pasted this analysis with it. It is not a measurement: its accuracy figures (up to 88% on
FER2013) are above the best published single model (73.28%), which is why the design measures
everything itself.

**[The pasted analysis, verbatim]**

Deploying a **Facial Emotion Recognition (FER)** pipeline on a **Raspberry Pi 5** (quad-core ARM Cortex-A76 @ 2.4 GHz) requires choosing architectures that balance classification accuracy, parameter footprint, and low-latency throughput.

The complete pipeline consists of two steps: **Face Detection/Crop** followed by **Emotion Classification**. Below is a comparative analysis and indicative benchmark of key lightweight FER classification models, optimized for deployment on the Raspberry Pi 5.

---

### Model Comparison & Architectural Trade-offs

| Model Architecture | Parameter Count | Footprint (FP16 / INT8 TFLite) | Typical FER2013 Accuracy | Pi 5 Latency (Classifier Only) | Best Suited For |
| --- | --- | --- | --- | --- | --- |
| **Mini-Xception** | ~60k – 2.1M | 0.8 MB – 2.5 MB | **66% – 68%** | **~3 – 6 ms** | Ultra-low power / FPS-critical streams |
| **MobileNetV2 / V3-Small** | ~1.5M – 3.4M | 3.0 MB – 6.0 MB | **72% – 76%** | **~8 – 14 ms** | Balanced edge deployment baseline |
| **DeepFace (VGG / Custom CNN)** | ~2.1M – 8.7M | 8 MB – 35 MB | **78% – 86%** | **~18 – 35 ms** | Higher precision in controlled lighting |
| **EfficientNet-Lite0** | ~3.4M | ~5.0 MB | **82% – 85%** | **~12 – 20 ms** | Feature-rich inputs (high precision) |

---

### Indicative End-to-End Pipeline Benchmarks (Raspberry Pi 5)

In practice, total latency $T_{\text{total}}$ is the sum of face detection, cropping/preprocessing, and classification:


$$T_{\text{total}} = T_{\text{detection}} + T_{\text{classifier}} + T_{\text{overhead}}$$

#### Pipeline Configuration Benchmarks (CPU - Single Frame / 640x480 Input)

1. **Ultra-Fast / Multi-Face Stream**
* **Face Detector:** MediaPipe Face Detection / OpenCV YuNet (~8 – 12 ms)
* **Emotion Classifier:** Mini-Xception (TFLite INT8) (~4 ms)
* **End-to-End Latency:** **~15 – 20 ms** (~50–60 FPS)
* **Accuracy Range:** ~66% – 70%
* **Verdict:** Best choice if you need to process video at native 30+ FPS or monitor multiple faces in parallel.


2. **Balanced Performance (Recommended Baseline)**
* **Face Detector:** YOLOv8n-face / YOLOv11n (ONNX / TFLite) (~18 – 25 ms)
* **Emotion Classifier:** MobileNetV2 or LightEmoNet (~8 – 12 ms)
* **End-to-End Latency:** **~30 – 40 ms** (~25–30 FPS)
* **Accuracy Range:** ~73% – 78%
* **Verdict:** Optimal blend of real-time speed and reliable classification for single-user interactions.


3. **High-Accuracy / Robust Pipeline**
* **Face Detector:** RetinaFace (ONNX quantized) (~35 – 50 ms)
* **Emotion Classifier:** DeepFace Framework / EfficientNet-Lite (~20 – 35 ms)
* **End-to-End Latency:** **~65 – 90 ms** (~11–15 FPS)
* **Accuracy Range:** ~82% – 88%
* **Verdict:** Ideal for snapshot analysis, stress monitoring kiosks, or applications where accuracy takes precedence over high frame rates.



---

### Hardware Optimization Guidelines for Pi 5

To maximize execution efficiency on the Raspberry Pi 5 CPU:

* **Use ONNX Runtime or TFLite with XNNPACK:** Ensure your runtime leverages ARM NEON instructions via execution providers like XNNPACK (`tflite_runtime`) or ONNX Runtime ARM build.
* **Quantization (INT8 / FP16):** Post-training INT8 quantization typically yields a 2x–3x speedup on ARM Cortex-A76 cores while reducing model size by up to 75% with under 1% loss in accuracy.
* **Frame Skipping & Region Tracking:** Instead of running heavy face detection on every frame, run face detection every $N$ frames and track bounding boxes using a simple tracker (e.g., SORT/ByteTrack or OpenCV KCF) between detections to keep latency minimal.

**[End of the pasted analysis]**

## 2. Second request, which narrowed the first (about 21:42)

The user wrote:

> First I need an indicative benchmark in terms of model performance: memory, latency and accuracy and then come on to a consesus on what kind of vision model best fits iro's raspberry pi 5 hardware to integrate with its existing working architecture "C:\Users\...\Downloads\IRO_Architecture_pi 1.pdf" (the same file as handoff/assets/IRO_Architecture_pi.pdf) and then I will create a seperate development branch for IRO addressing the following:

The roadmap they pasted for that later branch:

**[The pasted roadmap, verbatim]**

**My next milestone would be a stationary companion that notices a person, looks toward them, responds appropriately, and knows when to stay quiet.** Once that works reliably, I would introduce autonomous driving.

Your Pi 5 + two ESP32 architecture is a good foundation. Keep the Pi responsible for perception and decisions, the BODY ESP32 responsible for motor control and local safety, and the EYES ESP32 responsible for animation.

The attachment shows that you already have much of the expressive output: 25 scenes, coordinated eyes/head/sound, interruptible scene execution, serial board discovery, and timed motor commands. The main missing pieces are perception, behavior selection, feedback, and safety—not more animations.

:chatgpt-content-reference{index="5"}

Here is the development sequence I would follow. These are proposed engineering priorities, rather than claims about Mori’s internal implementation.

**1. Consolidate control before adding autonomy**

Currently, `teleop.py` and `companion.py` operate as separate applications, and the document mentions competing software/firmware versions. Make one authoritative robot service:

- One process owns the camera, audio devices, and ESP32 connections.
- Teleoperation becomes an input to that service.
- A behavior manager chooses actions through your existing `Director`.
- Logs record sensor events, selected behaviors, commands, and faults.
- Startup begins with motors disabled; autonomous motion requires an explicit ready state.

Introduce a command arbiter with this priority:

**Safety stop → manual takeover → autonomous behavior → idle animation.**

Also assign ownership of each actuator. Otherwise, face tracking may turn the head while a scene tries to shake it and then restore its resting position. A scene should temporarily acquire the head, release it when finished, and let tracking resume.

**Deliverable:** teleop and autonomous reactions run through the same service without fighting over hardware.

**2. Make motion trustworthy**

The attachment identifies several issues I would resolve before autonomous movement:

| Current issue | Next action |
|---|---|
| Wheel-drop switches are wired but unused | Read them on BODY and stop locally when triggered |
| No obstacle or cliff sensing | Add bumper/proximity coverage and downward cliff sensors before floor autonomy |
| Wheel encoder noise | Inspect signals, grounding and wiring; then add suitable filtering and restore feedback |
| Head position estimated from motor runtime | Add position sensing and calibrated travel limits |
| Lift homes by running beyond estimated travel time | Verify built-in end protection; add limit/current feedback where needed |
| Pi uses a separate phone charger | Validate battery power delivery under simultaneous compute, audio and motor load |

A wheel-drop switch detects suspension extension; **it is not an early cliff detector**. Similarly, one forward distance sensor cannot protect against side obstacles during rotation.

Keep your existing command timeouts, but add a BODY-side command lease: if fresh control commands stop arriving, motion expires. A firmware watchdog addresses a different failure—an unresponsive MCU—and should complement that mechanism. ESP-IDF provides watchdog facilities for this purpose. [— ESP-IDF Programming Guide latest documentation](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/system/wdts.html?highlight=watchdog\&utm_source=chatgpt.com)

I would also measure loaded and stall current for every motor against the TB6612FNG’s electrical and thermal limits. Toshiba lists 1.2 A per channel and tightly constrained pulse-current ratings; the peak figure is not a continuous operating allowance. [toshiba-semicon-storage.com](https://toshiba-semicon-storage.com/info/TB6612FNG_datasheet_en_20141001.pdf?did=10660\&prodName=TB6612FNG\&utm_source=chatgpt.com)

For the Pi supply, account for peripheral demand and USB-C power negotiation, not just the converter’s advertised wattage. Raspberry Pi recommends 5 V/5 A for the Pi 5; using 3 A restricts available peripheral power. [Raspberry Pi Documentation](https://www.raspberrypi.com/documentation/computers/getting-started.html?utm_source=chatgpt.com)

**Deliverable:** disconnecting USB, killing the Pi service, triggering a sensor, or rebooting a controller produces a predictable safe state.

**3. Add social attention with the wheels disabled**

Use the existing camera for robot perception, sharing captured frames with the debugging stream.

Start with:

1. Face/person detection.
2. Tracking one selected person across frames.
3. Eye gaze toward the person.
4. Small, bounded head corrections.
5. A calm response when the person disappears.

Publish observations such as:

`track_id, horizontal_error, bounding_box, confidence, timestamp`

The timestamp matters: a confident detection from an old frame must not keep controlling the robot.

Use a deadband, filtered measurements, and limited acceleration to prevent head jitter. Your current eye protocol only supports left/right/center, so begin with those three directions; add continuous gaze coordinates later if the visual benefit justifies it.

**Do not promise a frame rate before benchmarking the complete workload.** Measure camera capture, inference, audio, animation, CPU temperature, and response latency together.

**Deliverable:** someone entering the room receives a glance and greeting; moving sideways produces smooth attention; leaving does not cause frantic searching.

**4. Build the emotional behavior policy**

This is where the robot starts becoming a companion. A phrase-to-emotion mapping alone cannot produce coherent social behavior.

Keep three concepts separate:

| Concept | Example | Purpose |
|---|---|---|
| Observed context | Person present, speaking, recently greeted | Describes available evidence |
| Robot internal state | Energy, engagement, arousal | Gives behavior continuity |
| Selected expression | Curious glance, soft acknowledgment, excited greeting | Communicates the response |

For example, “I had a bad day” should raise a possible distress cue. The policy can select a quiet comfort response without declaring that it knows the user’s emotional state.

I would begin with a hierarchical state machine:

- **Sleep:** minimal activity; defined wake trigger.
- **Idle:** subtle, infrequent animation.
- **Attend:** orient toward a person.
- **Interact:** listen and select a response.
- **Quiet:** remain present without repeatedly initiating.
- **Fault:** inhibit unsafe actions.

Teleop takeover and safety overrides sit above these states.

Add cooldowns, interruption handling, and gradual state decay. These prevent repeated greetings, constant noises, and abrupt emotional changes. Let interaction—not randomness—drive most expressive behavior.

**Deliverable:** a ten-minute interaction feels consistent, responsive, and comfortable.

**5. Improve listening before expanding language generation**

First decide whether the intended companion communicates mainly through expressive sounds or through spoken conversation. I would prove the expressive version first using your existing sound library.

Improve the audio pipeline in this order:

1. Reliable audio capture and voice activity detection.
2. Wake/engagement rules and a clear mute control.
3. Prevention of reactions to its own speaker.
4. Recognition of a small set of useful intents.
5. Optional broader language understanding.

Useful initial intents include greeting, stop, sleep, wake, quiet, come closer, and “leave me alone.” Spoken stop is an additional interface, not the sole emergency mechanism.

Before attempting sound localization, verify that both INMP441 microphones actually produce separate, synchronized channels. Their left/right selection determines which I²S slot each microphone drives. [invensense.tdk.com](https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf?utm_source=chatgpt.com)

Then test direction estimation in the real enclosure with motors and speaker operating. Two microphones can help estimate direction, but ambiguity and room reflections mean you should confirm the target visually.

If you introduce an LLM, allow it to propose bounded intents such as `comfort` or `greet`. **It should never generate raw motor commands.** The behavior manager validates and executes the proposal, with a local fallback when inference or networking fails.

**Deliverable:** the robot handles interruptions, silence, ambiguous speech, and network loss gracefully.

**6. Add consent-based, limited mobility**

Begin with “turn toward me,” then “approach a little,” and only then following.

Following requires:

- A selected target that persists across frames.
- Measured separation and obstacle clearance.
- Working wheel feedback and bounded acceleration.
- Stop behavior for stale perception, lost targets, and sensor faults.
- A defined operating area and explicit user activation.

Face-box size can provide a rough visual cue, but I would not use it as the only distance measurement. Also account for head rotation: a face centered in the camera does not necessarily mean the person is directly ahead of the chassis.

Initially, losing the person should stop translation. Add bounded searching only after the surrounding-space sensing supports it.

**Deliverable:** controlled following in a clear test area, with repeatable stopping performance.

**7. Add memory and evaluate the companion experience**

Start with small, inspectable memories: preferred name, volume, quiet hours, and whether proactive greetings are welcome. Provide a way to view and erase them. Avoid storing raw audio/video by default.

Evaluate both engineering performance and social behavior:

| Area | What I would measure |
|---|---|
| Safety | Actual stopping distance, fault response, stale-command handling |
| Attention | Tracking stability, target switching, lost-target behavior |
| Interaction | Response latency, missed interruptions, repeated greetings |
| Emotional behavior | Whether users understand expressions and find them appropriate |
| Reliability | Brownouts, thermal throttling, USB recovery, long-session failures |

My first integrated demo would be:

> IRO notices someone, looks toward them, greets them once, listens, responds with an appropriate scene, and settles quietly when the interaction ends. Manual takeover works throughout.

That is the strongest next step from your current platform: **make attention and behavior convincing, prove the control system reliable, then let the companion move.**

**[End of the pasted roadmap]**

## 3. Answers given afterwards

- To Claude's summary of the approach: "proceed ahead".
- To the design's open questions:
  - Pi access: "Not for a while".
  - A second labelled test set: "None for now".
  - Working distance: "All within ~2 m".
  - The two pending iro fixes: "Commit them first (Recommended)" (done: commit 405c2c9).

## 4. 2026-11-11: hand over to another machine

After `/codex:adversarial-review` (approve, no findings) and `/codex:review` (blocked by the laptop's
policy) ran on the design, the user wrote:

> proceed to commit and push all the updates. Also assume that the next claude session after your
> commits and push will be picked up by another claude code session from another system so make sure
> to push all the relevant dependencies of the developed work and document the handoff properly

The design itself was **not** approved by then; it still waits for the user's go-ahead.
