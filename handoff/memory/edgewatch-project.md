---
name: edgewatch-project
description: edgewatch repo at C:\Users\ramkumar.pri\EmotionBot\edgewatch — fall-detection pipeline + emotion profile + IRO autonomy; branch history and which external models it implements
metadata:
  type: project
---

Repo: `C:\Users\ramkumar.pri\EmotionBot\edgewatch`, private remote github.com/PrithiveenKumaarRamkumar/edgewatch (origin default branch: local-cpu-laya). Linear history: main (Pi 5 + Hailo) ← local-cpu ← local-cpu-laya (fall + Laya) ← local-cpu-emotion (deepface) ← local-cpu-emotion-fer (FER-Plus) ← iro-autonomy-handoff (IRO autonomy + first handoff) ← iro-vision-bench (the vision benchmark — design, code, the 2026-11-12 results and a recommendation awaiting the user's consensus — and the second laptop's handoff; pushed 2026-11-11 to 13) ← **iro-companion** (newest, made 2026-11-13 at the user's request: the branch for developing IRO as a companion; `iro-robot/` holds IRO's untouched `~/pi` as `pi_prithiveen/` and `~/pi2`; work here unless told otherwise, the benchmark's own results go to iro-vision-bench). Nothing merged into main.

**External models it implements** (the user listed these 2026-11-10):
- github.com/vicksam/fer-model — FER-Plus, converted to `ferplus_pd.onnx` (no license: own robot only);
- github.com/google-ai-edge/mediapipe — BlazeFace face detector for the FER flavour (installed `--no-deps`);
- github.com/serengil/deepface — its published FER-2013 emotion ONNX graph, no TensorFlow;
- huggingface.co/convaiinnovations/laya — typed decisions, converted safetensors→ONNX without PyTorch (fp32 44/44 parity; int8 recipe keeps MLP-out + head fp32).

Non-obvious points not to re-derive: zero-shot Laya's `fell` and `person_present` are wrong on this footage (hence `laya.fell_from_tracker`, `laya.from_vlm`); its answers move with irrelevant wording (never put the model's name in its input). Full state in HANDOFF.md and docs/LOCAL.md; first-laptop numbers were on battery at ~49%.

**Why:** continuing this project across sessions and machines.
**How to apply:** read HANDOFF.md / handoff/README.md for details instead of trusting this summary for numbers. Related: [[eldercare-fall-camera]], [[iro-robot-autonomy]], [[second-laptop]].
