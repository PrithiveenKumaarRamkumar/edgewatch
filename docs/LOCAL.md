# Local CPU mode (branch `local-cpu`)

Run the whole pipeline and the benchmark on an ordinary laptop or desktop: no Raspberry Pi, no Hailo
HAT, no GPU. The live dashboard mirrors the original demo's layout: the camera stream on top, then
the scene description, timings, decision bars, the event line and spoken check-ins.

| Layer | Pi 5 + Hailo (`main`) | Local CPU (`local-cpu`) |
|---|---|---|
| Detector | YOLO-nano HEF on the NPU | YOLOv8n ONNX on ONNX Runtime: all four cores while the VLM is idle (~12 fps), one while it works (~5 fps) |
| VLM | llama.cpp GGUF, Qwen2-VL on a Hailo-10H | LFM2.5-VL-450M (or 1.6B) on ONNX Runtime in-process; small GGUF models where llama.cpp may run |
| Decisions | OpenJev (Verdict on the CPU) | [Laya](https://huggingface.co/convaiinnovations/laya) in-process on ONNX Runtime, converted from its weights without PyTorch; the tracker's descent decides whether it was a fall. Without Laya: VLM-direct |
| Output | logs and the local API | the same, plus the dashboard at http://127.0.0.1:8765/ |

Everything on the local path runs inside the Python process (ONNX Runtime, tokenizers, Pillow).
No llama.cpp binary and no PyTorch are needed, so it also works on managed Windows machines whose
application control blocks unsigned executables.

## Quick start

```powershell
git checkout local-cpu
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[cv,dev,local]"
.\.venv\Scripts\python -m edgewatch models download-onnx yolov8n
.\.venv\Scripts\python -m edgewatch models download lfm25-vl-450m-ort-q4-vq8  # 0.7 GB
.\.venv\Scripts\python -m edgewatch --config configs/local.yaml laya install    # 0.85 GB download, ~3 min to convert
.\.venv\Scripts\python -m edgewatch --config configs/local.yaml run --hold
```

Then open http://127.0.0.1:8765/. The default source is the demo video
(`~/Downloads/VisionLearning_Project.mp4`), cropped to its camera feed so the old dashboard's text and
captions are not what the models read. Other sources:

```powershell
python -m edgewatch --config configs/local.yaml run --source 0                  # webcam
python -m edgewatch --config configs/local.yaml run --source clip.mp4 --loop    # any video, looped
python -m edgewatch --config configs/local.yaml --set incident.voice.name=Bryan run --hold
python -m edgewatch --config configs/local.yaml --set semantic.vlm=lfm25-vl-450m-ort-q8 run
```

On the dashboard, "Enable voice" makes the browser speak the check-in prompts ("Bryan, are you okay?
Have you fallen?"). They are also burned into the stream as captions. Nothing listens for a reply:
the escalation prompt only says what a real deployment would do.

## Models for local runs

| Registry name | Runtime | Decoder / vision | Download |
|---|---|---|---|
| `lfm25-vl-450m-ort-q4` | ONNX Runtime | q4 / fp16 | 0.8 GB |
| `lfm25-vl-450m-ort-q8` | ONNX Runtime | q8 / fp16 | 1.0 GB |
| `lfm25-vl-450m-ort-q4-vq8` | ONNX Runtime | q4 / q8 | 0.7 GB |
| `lfm25-vl-450m-ort-q8-vq8` | ONNX Runtime | q8 / q8 | 0.9 GB |
| `lfm25-vl-1.6b-ort-q4` / `-q8` | ONNX Runtime | q4 or q8 / fp16 | 2.3 / 2.9 GB |
| `lfm25-vl-450m-q4` / `-q8` | llama.cpp | Q4_0 or Q8_0 / Q8_0 | 0.32 / 0.48 GB |
| `smolvlm-256m`, `smolvlm2-256m`, `smolvlm2-500m` | llama.cpp | Q8_0 / Q8_0 | 0.28 to 0.55 GB |
| `internvl3-1b` | llama.cpp | Q8_0 / Q8_0 | 1.0 GB |

Downloads share files: all 450M ONNX variants together are 1.5 GB.

Decision models (`configs/models.yaml` → `deciders`), installed with `python -m edgewatch laya install --model <name>`:

| Registry name | Checkpoint | On disk |
|---|---|---|
| `laya-en-int8` (default) | `convaiinnovations/laya` root: English, ModernBERT-large, 421M, 512 tokens | 0.78 GB |
| `laya-en-fp32` | the same, unquantized: identical to official Laya | 1.58 GB |
| `laya-typed-decisions-int8` | `typed-decisions/`: fine-tuned on four business workflows | ~0.8 GB |
| `laya-multilingual-int8` | `multilingual/`: mmBERT-base, 322M, 100+ languages | not measured |

The install downloads the safetensors checkpoint, converts it to ONNX (fp32), and for the int8 entries
quantizes that graph. Only the English checkpoint was installed and measured here.

## Benchmark

```powershell
python -m edgewatch demo-set                                                   # labelled samples + clips
python -m edgewatch --config configs/local.yaml bench detector --bench configs/bench_local.yaml
python -m edgewatch --config configs/local.yaml bench vlm --bench configs/bench_local.yaml --tags event
python -m edgewatch --config configs/local.yaml bench replay --bench configs/bench_local.yaml
python -m edgewatch report runs/<run>
```

`--tags event` runs only the eight multi-frame event samples, about three minutes per model. Without
it, all 49 samples run. Models whose runtime cannot start (llama.cpp where it is blocked) are skipped
and the report names the reason. The VLM benchmark's direct answers use the same prompt as the
pipeline's fallback (`direct_prompt`, `direct_description` in `configs/bench_local.yaml`).

## Results on a Surface Laptop 3

Intel Core i7-1065G7 (4 cores, 8 threads, 15 W), 16 GB, no GPU, Windows 11, on AC power with the
Balanced plan. On battery the same runs took about twice as long (first token 5.6 to 6.1 s instead
of 2.8 to 3.2 s), so plug in before benchmarking. A thin laptop drifts with temperature by tens of
percent; treat these numbers as a guide.

### Detector: YOLOv8n alone, 400 frames of the fall clip

| Configuration | FPS | Inference p50 | p95 | CPU |
|---|---|---|---|---|
| ONNX Runtime, 1 thread | 4.7 | 202 ms | 261 ms | 110% |
| ONNX Runtime, 4 threads | 8.1 | 111 ms | 155 ms | 306% |
| ONNX Runtime, 4 spinning threads | 13.1 | 65 ms | 83 ms | 412% |
| OpenCV DNN | 3.1 | 315 ms | 375 ms | 107% |

The pipeline keeps two sessions: four spinning threads while the VLM is idle (75 to 85 ms per frame
there) and one thread while it works (170 to 200 ms), so the two never fight over the cores.

### VLM: the four LFM2.5-VL-450M ONNX variants

Eight labelled event samples from the demo (fall, sit-down, get-up, walking, ball, lying still,
standing, sitting still), three frames each at 384 px, four threads, after one warm-up pass. A
narration prompt is 341 tokens, 252 of them image tokens.

| Decoder / vision encoder | Download | Peak RSS | Load | First token | Narration | Decode |
|---|---|---|---|---|---|---|
| q4 / fp16 | 804 MB | 1.39 GB | 2.6 s | 3.02 s | 4.92 s | 28.7 tok/s |
| **q4 / q8** (`lfm25-vl-450m-ort-q4-vq8`, default) | 726 MB | 1.14 GB | 2.9 s | 2.75 s | 4.77 s | 27.9 tok/s |
| q8 / fp16 | 957 MB | 1.55 GB | 5.1 s | 3.15 s | 5.38 s | 25.2 tok/s |
| q8 / q8 | 878 MB | 1.29 GB | 3.5 s | 2.93 s | 5.51 s | 23.7 tok/s |

With the pipeline's fallback prompt, all four variants gave the same answers on these samples:
valid JSON 8 of 8, person present 8/8, posture 8/8, on the floor 6/8, fell 4/5 and descent 0/3
(see below for what those two mean). A fallback answer takes 7.1 s with q4 / q8 and 6.5 s with
q8 / q8 (the q8 decoder writes shorter answers). Quantization made no difference to accuracy here,
so the default is the smallest and fastest variant.

### What a 450M VLM can and cannot answer

Prompt variants were compared on the same eight samples with the q4 and q8 decoders.

- **It reads the current state well.** Posture 8/8 and person present 8/8. On the floor 6/8: a
  person sitting on a yoga mat is "not on the floor".
- **It cannot tell whether someone fell.** With one wording it answers `fell: true` for everyone,
  people standing included. With another it answers `false` for everyone, the fall included.
  `descent` is always `none` or left out. The accuracy figures hide this: only one of the eight
  samples is a fall, so "always false" scores 4/5.
- **It reads three frames as three people.** Asked to describe each person, it writes "Person 1 ...
  Person 2 ... Person 3", whatever the wording. In the JSON it puts them in three different rooms.
  Saying the frames come from one camera and show the same person, and asking for the latest
  frame, raised posture from 4/8 to 8/8, but did not fix the narration. So scene checks send only
  the latest frame: one coherent description in 3.9 s instead of 4.7 s.
- **A compact prompt is not worth it.** A one-line JSON template (653 characters instead of 1,242)
  saved about 2 s per answer, but the q4 decoder got 13 of 32 answers right instead of 23, and two
  of eight replies were not valid JSON. The model copied the first option of `true|false`, pasted
  the field meanings into the description and invented fields.
- **Small models overrun word limits.** With the description first, the q8 decoder ran out of
  tokens before the answers on 3 of 8 samples. With the description last, every reply parsed, and
  the q8 decoder answered in 47 tokens instead of 135. In live runs, though, the model then left
  the description out altogether. When that happens the scene line is built from the answers
  ("Person lying down, on the floor."), which are its most reliable output anyway.

### How the tracker decides on a fall

`fell` and `descent` come from the tracker whenever it timed the descent: with Laya deciding (see
below), and in the VLM-direct fallback. A fall means the person is down now (Laya or the VLM has
them on the floor, lying, kneeling or out of view) and either:

- their head dropped at 0.85 standing heights per second or faster, or
- the detector lost them part-way down.

This is the demo's own split: Jev judges how fast someone went down, and the VLM looks at where
they are now. The 17 descents measured in this footage (live runs and clip replays) look like this:

| | Peak head speed (standing heights/s) | Lost part-way down |
|---|---|---|
| Falls (8) | 0.96 to 2.20, and 0.72 once (detector at ~5 fps) | 5 of 8 |
| Sit-downs (9) | 0.50 to 0.77 | 0 of 9 |

Duration separates them worse: under CPU load the 0.70 s fall was timed at 2.07 s. Re-scored on
every logged descent that has a VLM answer, the rule gets 12 of 12 (6 falls, 6 sit-downs). Both
signs are calibrated on one person in one room. Treat them as a stopgap until a decision model
can judge falls here, not a validated detector. They lean towards a check-in, because a missed
fall costs more than an extra "are you okay?". The dashboard marks tracker answers ("POSSIBLE
FALL · TRACKER") and shows the measured speed. Set `semantic.direct_motion.enabled: false` to get
the VLM's own answers back, or `laya.fell_from_tracker: false` to get Laya's.

### Laya: the decision model, on this laptop

[Laya](https://huggingface.co/convaiinnovations/laya) (Convai Innovations, Apache-2.0) answers typed
questions (noul, choice, score) about a text in one forward pass: a ModernBERT-large encoder plus a
decision head, with calibrated temperatures per question type. It takes OpenJev's place here. OpenJev
needs PyTorch, which cannot load on this machine, and so does the `laya` package itself.

**How it runs without PyTorch.** The checkpoint is a plain safetensors file. `laya install` reads it with
NumPy and writes the same computation as standard ONNX operators
(`src/edgewatch/decision/laya_onnx.py`): ModernBERT's alternating global and 128-token sliding-window
attention with their two RoPE bases, the gated GELU MLP, the 2-layer decision head, the option-marker
scorer and the act head. Prompt building and the calibrated decoding are laya 0.3.4's
(`src/edgewatch/decision/laya.py`). `LayaDecider` has the OpenJev client's interface, so the pipeline
and `bench openjev` use it where they used OpenJev.

**Checked against official Laya.** Convai's LiteRT package (`litert-community/Laya-English-LiteRT`)
publishes reference rows produced by official laya 0.3.4 on the current English checkpoint (the same
SHA-256). `laya check` replays them:

| Graph | Size | Rows | Same token ids | Same top answer | Largest probability difference | 7 questions, 1,397 tokens |
|---|---|---|---|---|---|---|
| fp32 (`laya-en-fp32`) | 1.58 GB | 44 (10 fixtures) | 44 | 44 | 0.000007 | 17.4 s |
| int8, every MatMul | 0.48 GB | 44 | 44 | 37 | 0.53 | not used |
| **int8, MLP-out and head in fp32** (`laya-en-int8`, default) | 0.78 GB | 44 | 44 | 43 | 0.18 | 7.7 s |

The fp32 graph gave the official answer on every row, to four decimals. Dynamic int8 on every
MatMul was 2.6 times faster but changed 7 of 44 top answers. Each encoder layer's MLP output
projection reads GELU(x) × gate, which is heavy-tailed, and per-tensor activation quantization
flattens it. Keeping those projections and the decision head in fp32 fixed 6 of the 7 changed
answers. The timings were taken on battery; expect about half on AC.

**What it answers right on this footage, zero-shot.** fp32, on evidence built the way the pipeline
builds it: the detector's measurements with the speed in words, plus the VLM's answers as a sentence.
`python scripts/laya_probe.py` reproduces this table.

| Case | fell | on floor | needs help | posture | descent | person present |
|---|---|---|---|---|---|---|
| fall, fast | 0.54 | 0.81 | 0.65 | lying | uncontrolled | 0.15 |
| fall, lost from view | 0.79 | 0.78 | 0.56 | lying | uncontrolled | 0.22 |
| sit-down, VLM says on the floor | 0.53 | 0.35 | 0.13 | sitting | controlled | 0.15 |
| sit-down, VLM says on a chair | 0.50 | 0.22 | 0.08 | sitting | controlled | 0.17 |
| got back up | 0.18 | 0.10 | 0.00 | standing | (controlled) | 0.25 |
| recheck 12 s after the fall | 0.20 | 0.83 | 0.26 | lying | controlled | 0.13 |
| recheck 12 s after the sit-down | 0.61 | 0.71 | 0.14 | sitting | controlled | 0.09 |

The breakdown by question:
- **Reliable:** posture (7 of 7), the descent's kind at the descent itself (4 of 4), and mostly on
  the floor.
- **Not usable as a fall signal:** `fell` (0.54 for a fast fall, 0.53 for a sit-down, 0.20 at the
  recheck after the fall).
- **Stuck:** `person present` stays near "no" (0.09–0.25) although every state describes a person.
  This is the noul failure Laya's own model card lists (issue #156).
- **Sensitive to irrelevant wording.** A first run named the VLM `lfm25-vl-450m` in the evidence
  instead of `lfm25-vl-450m-ort-q4-vq8`. That change alone moved answers by up to 0.29: needs help
  for the fast fall went from 0.36 to 0.65, and its `fell` crossed 0.5 (0.43 to 0.54). No posture or
  descent answer changed.
- **The model card's workaround** (the same questions as two-option choices with neutral keys,
  `--ab`) moved `person present` to 0.24–0.75 and separated `needs help` for falls (0.74–0.84) from
  the sit-down itself (0.27–0.34). `fell` still never passed 0.55.

The model card also says the base checkpoints are a base to fine-tune, not a zero-shot decision
engine. Fine-tuning needs PyTorch, so it is not possible on this machine.

**How the pipeline uses it** (`configs/local.yaml`):
- **The VLM answers only what it sees.** It is asked only person present, posture and on the floor
  (`semantic.evidence: direct`), which a 450M model gets right, and its answers become a sentence
  ("Person lying down, on the floor.").
- **The descent's speed is put into words** against this camera's calibration (`speed_words`), so a
  text model can use it.
- **Laya answers the rest:** on the floor, needs help, posture and concern.
- **`fell` and `descent` come from the tracker** when it timed the descent
  (`laya.fell_from_tracker`), so Laya is not asked them.
- **`person present` comes from the VLM** (`laya.from_vlm`).
- **Rechecks and low-posture checks** also get a line on how the person went down earlier.
- **The dashboard names the source of every answer** (TRACKER, VLM, or Laya's probabilities).
- **Scene checks only refresh the description;** Laya decides on events.

A 5-question decision is about 1,000 tokens: 6.6 s on battery, and 6.3–6.9 s in the throttled replay
below.

### End to end: the labelled clips in real time

`bench replay` plays each clip through the whole pipeline in real time, with the default model.

| Clip | Expected | Outcome | Descent timed (truth) | Flagged | Confirmed | Detector: VLM idle / busy |
|---|---|---|---|---|---|---|
| fall | an incident | confirmed | 0.83 s (0.70 s) | +0.2 s | +7.6 s | 81 / 169 ms |
| get-up | not scored | no incident | | | | 85 ms |
| sit-down | no incident | resolved as a false alarm | 1.30 s (1.4 s) | | | 83 / 182 ms |

Times are relative to the person reaching the floor. Without a VLM, the same clips open incidents
that are never confirmed or cleared.

With Laya deciding (the current `configs/local.yaml`), the outcomes are the same:

| Clip | Outcome | Laya's answers | VLM / Laya per decision | Confirmed |
|---|---|---|---|---|
| fall | confirmed | lying, on the floor 0.72, needs help 0.41, concern "possible fall or injury"; fell: tracker (lost from view part-way down; peak 0.71 heights/s at the throttled frame rate) | 11.8 s / 6.9 s | +19.3 s |
| get-up | no incident | | | |
| sit-down | resolved as a false alarm | kneeling, then sitting; on the floor 0.41 / 0.12; needs help 0.17 / 0.03; fell: tracker (slow) | 13.8 s / 6.3 s | |

That run was on AC power but at 16% charge, and the laptop was throttled: the detector took 164 to
173 ms per frame with the VLM idle (81 to 85 ms in the run above) and 540 to 720 ms with it busy
(169 to 182 ms). Its times are not comparable with the table above; its outcomes are. Laya adds
one decision pass after the VLM: about 6.5 s throttled, and likely about half that at full speed,
which was not measured.

### Sharing four cores

Each of these was measured on this laptop:

- **Tight vision padding.** The vision encoder's input is padded to the image's own patch count
  instead of the 1,024-patch maximum. The output is identical (max |difference| = 0) and the
  encoder runs 3.4 to 4.3 times faster.
- **q8 vision encoder.** It beats fp16 on x86 (integer VNNI kernels): 360 vs 541 ms per frame.
- **No spinning for the VLM.** With both the detector's and the VLM's ONNX Runtime threads
  spinning, prefill was 6 times slower.
- **Two detector sessions.** Four spinning threads while the VLM is idle, one thread while it works.
- **Motion alarm.** When a person's head drops 15% of their standing height within 0.6 s, a running
  scene check is cancelled at once. `RunOptions.terminate` cuts even a vision or prefill pass, in
  0.02 s. New scene checks then wait 3 s, so the detector times the descent at full rate. In the
  fall replay this moved the measured peak speed from 0.96 to 1.03.
- **Event analyses pre-empt scene checks** between decode steps.
- **Pinned keyframes.** Each job's keyframes are pinned as they arrive, so a slow job never loses
  them to the 20 s buffer.
- **Late decisions close only their own incident.** On battery, the check of the demo's opening
  close-up finished 2 s after the fall. Its "false alarm" closed the incident the fall had joined.
  Now a descent newer than the decided event opens an incident of its own at once, and the fall's
  own decision confirms it.
- **Stale decisions change nothing.** In the same slow run, a recheck of the fall's incident ran
  50 s late and confirmed the sit-down's incident. Now a recheck whose incident has closed is
  dropped before it reaches the VLM. A decision about a moment before the open incident began only
  goes into its record. With nothing open, a decision about a moment before the person last got
  back up opens nothing.
- **Late frames are dropped**, as on a live camera.

## Limits on this machine

- With the VLM-direct fallback, a fall is confirmed 7 to 8 s after the person reaches the floor.
  Laya adds its decision pass (a few seconds at full speed, 6 to 7 s throttled). The original demo,
  on cloud models, ran a second or two behind. Three frames are 252 image tokens: about 3 s of
  prefill and 2 to 3 s of decoding.
- Laya runs zero-shot here. Its base checkpoint does not separate falls from sit-downs, so the
  tracker still decides that, and its "person present" answer is stuck, so the VLM gives that one.
  Fine-tuning Laya on labelled decisions from this camera is what its authors recommend, and that
  needs PyTorch (another machine).
- OpenJev and the `laya` package cannot run here: PyTorch needs `vcruntime140_threads.dll` from a
  newer Visual C++ redistributable than this machine has, and installing one needs an administrator.
  Set `laya.enabled: false` and `openjev.enabled: true` to use an OpenJev or `laya-serve` server
  elsewhere (`openjev.base_url`).
- Application control blocks llama.cpp here, so the GGUF models (SmolVLM 256M/500M, Moondream 2,
  Qwen-VL, InternVL3 1B, LFM2.5-VL GGUF) were not measured on this laptop. The 1.6B ONNX export
  (2.3 GB) was not downloaded.
- YOLOv8n loses a person who rolls on the floor. The tracker keeps a low-score track for up to 15 s.
- The voice prompts are spoken by the browser. Nothing listens for a reply.

## How the ONNX VLM works

Liquid AI publishes LFM2.5-VL as three ONNX graphs: a vision encoder, a token embedding table and a
stateful decoder. `src/edgewatch/vlm/lfm2vl.py` does the rest without PyTorch:

- The image processor is a numpy port of transformers' torchvision-only one. It handles the smart
  resize to multiples of 32 within 64 to 256 image tokens, 512 px tiles plus a thumbnail for large
  images, and 16 px patches flattened as (y, x, channel).
- The prompt follows the checkpoint's chat template. Each `<image>` expands to `<|image_start|>`,
  the per-tile tokens and `<|image_end|>`.
- Every call checks that the prompt's image-token count equals the number of embeddings the encoder
  returns, so any preprocessing drift fails loudly instead of producing quietly worse answers.

## Locked-down Windows machines

- Application control can refuse unsigned executables, including llama.cpp's binaries and pip's
  `.exe` launchers. Use `python -m edgewatch`. The ONNX Runtime path needs no executables.
- On a Visual C++ runtime older than 14.40, onnxruntime crashes on import. edgewatch copies the newer
  `msvcp140.dll` that numpy's wheel already contains to `models/runtime/` and loads it first
  (`edgewatch/winrt.py`). Installing the current Microsoft Visual C++ Redistributable makes this
  unnecessary. PyTorch, and with it OpenJev's CPU backends, needs that redistributable. Laya does
  not: edgewatch converts its weights to ONNX itself.
- `python -m edgewatch doctor` reports both conditions.
