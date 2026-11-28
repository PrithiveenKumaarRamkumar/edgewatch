---
name: edgewatch-project
description: edgewatch repo at C:\Users\ramkumar.pri\EmotionBot\edgewatch on the first two laptops and C:\Users\TEMP.NUNET.000\Desktop\iro\edgewatch on the third — fall-detection pipeline + emotion profile + IRO autonomy; branch history and which external models it implements
metadata:
  type: project
---

Repo: `C:\Users\ramkumar.pri\EmotionBot\edgewatch` on the first two laptops, `C:\Users\TEMP.NUNET.000\Desktop\iro\edgewatch` on the third, private remote github.com/PrithiveenKumaarRamkumar/edgewatch (origin default branch: local-cpu-laya). Linear history: main (Pi 5 + Hailo) ← local-cpu ← local-cpu-laya (fall + Laya) ← local-cpu-emotion (deepface) ← local-cpu-emotion-fer (FER-Plus) ← iro-autonomy-handoff (IRO autonomy + first handoff) ← iro-vision-bench (the vision benchmark — design, code, the 2026-11-12 laptop and 2026-11-13 Pi results, and the recommendation the user agreed as 1a, 2a, 3b — and the second laptop's handoff; pushed 2026-11-11 to 14) ← **iro-companion** (newest, made 2026-11-13 at the user's request: the branch for developing IRO as a companion and the branch a new session runs from; `iro-robot/` holds IRO's untouched `~/pi` as `pi_prithiveen/` and `~/pi2`; work here unless told otherwise, the benchmark's own results go to iro-vision-bench). Nothing merged into main.

**`models/` is in git through Git LFS since 2026-11-14** (the user asked: "push the model files to the repo"), on iro-vision-bench (1e85d7e) and iro-companion only: 46 files, 3.26 GB, `.gitattributes` `models/** filter=lfs diff=lfs merge=lfs -text`, and `.gitignore` re-includes `models/**`. Older branches don't track it, so switching to one removes `models/` from the working tree until you switch back (restored from `.git/lfs/objects`); switch freely between the two. To merge iro-vision-bench into iro-companion without that churn, both must track the same files (they do now). LFS hooks are installed in this checkout (`git lfs install --local`). `data/` and `runs/` stay out of git.

**External models it implements** (the user listed these 2026-11-10):
- github.com/vicksam/fer-model — FER-Plus, converted to `ferplus_pd.onnx` (no license: own robot only);
- github.com/google-ai-edge/mediapipe — BlazeFace face detector for the FER flavour (installed `--no-deps`);
- github.com/serengil/deepface — its published FER-2013 emotion ONNX graph, no TensorFlow;
- huggingface.co/convaiinnovations/laya — typed decisions, converted safetensors→ONNX without PyTorch (fp32 44/44 parity; int8 recipe keeps MLP-out + head fp32).

Non-obvious points not to re-derive: zero-shot Laya's `fell` and `person_present` are wrong on this footage (hence `laya.fell_from_tracker`, `laya.from_vlm`); its answers move with irrelevant wording (never put the model's name in its input). Full state in HANDOFF.md and docs/LOCAL.md; first-laptop numbers were on battery at ~49%.

**Why:** continuing this project across sessions and machines.
**How to apply:** read HANDOFF.md / handoff/README.md for details instead of trusting this summary for numbers. Related: [[eldercare-fall-camera]], [[iro-robot-autonomy]], [[second-laptop]].
