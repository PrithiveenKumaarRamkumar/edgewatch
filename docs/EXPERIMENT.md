# Benchmark protocol

## Research questions

1. **Perception.** On a Pi 5, how do YOLOv8n, YOLO11n and YOLOv6n compare on the Hailo-8L, Hailo-8
   and Hailo-10H in latency, sustained frame rate and CPU load? What does the NPU's INT8 build
   cost against the same weights in float on the CPU?
2. **On-demand semantics.** For SmolVLM 256M/500M, LFM2.5-VL-1.6B (Q4 vs Q8, GGUF vs ONNX),
   Moondream 2 (F16, Q8, Q4) and Qwen3-VL-2B (Q4, Q8), plus Qwen2-VL-2B on the Hailo-10H: what
   are the cold-start time, time to first token, decode rate, end-to-end latency, peak memory and
   temperature on the Pi?
3. **Decisions.** Given the same evidence, how accurate and how well calibrated are:
   (a) VLM narration → OpenJev (Verdict, Laya);
   (b) the VLM answering the questions itself (JSON-schema constrained);
   (c) detector kinematics alone → OpenJev (`semantic.vlm: none`, state mode `context`);
   (d) d1-2B, which reads the images and the text in one pass?
4. **End to end.** How long from the person reaching the floor to a suspected and a confirmed
   incident? How many false incidents come from intentional sitting or lying down? How much does
   the detector slow down while a VLM runs (CPU contention)?

## Matrix

| Axis | Values | Where set |
|---|---|---|
| Detector | yolov8n, yolov11n, yolov6n HEF; yolov8n ONNX on the CPU | `bench.yaml: detector.configs` |
| VLM | 12 registry entries (see README) | `bench.yaml: vlm.models` |
| Image size | 384, 512, 768 (long side) | `vlm.image_max_side` |
| Keyframes | multi-image, or a labelled collage for single-image models | `vlm.multi_image` |
| Decision endpoint | verdict-cpu, laya-cpu, d1-2b-q4/q8, DiffusionGemma (GPU) | `openjev.endpoints` |
| Evidence | `vlm`, `vlm+context`, `context`, `image_only` | `openjev.state_modes` |

## Metrics

- **TTFT:** request start to the first streamed token. It includes image encoding, which
  dominates on a CPU. **Decode rate:** generated tokens per second after the first.
  **Total:** request start to end. **Cold:** the first request after loading, reported separately.
- **Load time:** server start to `/health` returning 200. **Peak RSS:** the server process tree.
  **Max temperature** and **throttled** come from `vcgencmd get_throttled`; `0x0` means never throttled.
- **Accuracy per question** against the labels. **Brier score:** the mean squared error of the
  probabilities (0 is perfect); it rewards calibrated confidence and punishes confident mistakes.
  Direct VLM answers have no probabilities and are scored as certain.
  **ECE:** the calibration error of P(fell).
- **Time to suspect / confirm:** from the labelled end of the fall to the incident's first
  `suspected` / `confirmed` transition. **False incidents:** confirmed incidents on clips labelled
  `expect_incident: false`.
- **Contention:** detector latency while the VLM worker is busy, against idle.

## Data

The bundled `data/demo` set (`python -m edgewatch demo-set`) is a smoke test from one staged demo.
For conclusions, record your own scenes:

```bash
python -m edgewatch capture --out data/home --every 2 --count 200    # frames + a samples.jsonl template
```

Then fill in `labels` with the question ids from `configs/questions.yaml`: `true`/`false` for
`noul`, an option name for `choice`, a level index for `score`. Leave out anything the frames
cannot show. Multi-frame samples (`images` plus `times` relative to the event) are what the
pipeline actually sends. Record clips for replay and describe them in `clips.jsonl` (format in
`src/edgewatch/bench/dataset.py`).

Cover at least these scenes, each several times, with different people, clothing and light:

- simulated falls forwards, backwards and sideways, and slumping from a chair (on crash mats, by
  able-bodied adults; never ask older adults to fall)
- intentionally lying down on the floor, a sofa and a bed; sitting on the floor; kneeling;
  bending to pick something up
- walking out of view; two people in the room; partial occlusion by furniture; night or low light
- hard negatives: pets, laundry piles, a person on a TV screen

## Procedure

1. Pi 5 with the 27 W supply, an active cooler and nothing else running. Note the cooling in the
   run notes.
2. `python -m edgewatch doctor` must pass.
3. Keep the thread count fixed (`vlm.threads`, default physical cores − 1) and prompt caching off
   (`cache_prompt: false`); repeats would otherwise be served from the KV cache.
4. Run order: `bench detector`, `bench vlm`, `bench openjev --vlm-run <vlm run>`, `bench replay`.
   Run the VLM benchmark once per Hailo configuration if the NPU is shared (Hailo-10H).
5. Discard runs with throttling, or report them separately.
6. `python -m edgewatch report <run>` writes report.md and CSVs. Compare models on the same
   samples (paired), and bootstrap over samples for confidence intervals before claiming a difference.

## Threats to validity

- Staged falls by young adults are faster, more controlled and more athletic than real falls of
  older adults. The demo's own fall was a crouch-and-roll that the original system called
  "controlled".
- One camera angle per run. Perception quality depends strongly on mounting height and angle.
- VLM answers depend on the prompt. Keep `configs/questions.yaml` fixed for a comparison and
  version it with the results.
- Verdict truncates at 512 tokens. Check `state_chars` in openjev_results.jsonl if long
  narrations are involved.
- The demo set's frames come from a phone screen recording of another system; its contexts were
  written from frame-by-frame measurements, not produced by edgewatch.
