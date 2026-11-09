---
name: eldercare-fall-camera
description: "User's team builds an AI eldercare fall-detection camera (Jev decision model by Typesafe AI); demo video analyzed 2026-11-05"
metadata:
  node_type: memory
  type: project
  originSessionId: 8df81990-27d4-4747-b42a-76441d5bd134
  modified: 2026-11-05T22:30:17.841Z
---

The user's team is building an AI eldercare camera for fall detection. Their description: rolling 20 s frame buffer; Jev (a "decision model" by Typesafe AI) judges how fast / how someone went down and whether they get back up; a second vision model "takes a closer look" when movement is ambiguous; the AI voice-checks the elder ("are you okay?") as a cheat for fall-vs-lying-down.

Demo video: ~/Downloads/VisionLearning_Project.mp4 (a single file, not a folder). Findings from the 2026-11-05 analysis: staged, operator-directed demo with two 4x fast-forward segments (66 s of video = ~80.5 s real); dashboard samples ~4 fps; fast classifier reacts 1.0–1.8 s after posture changes, reviews take 6–11 s, narrative text lags 4–8 s and merged the operator and actor into one person; descent estimates 1.00 s vs 0.75 s (truth ~0.70 s); voice escalation to family/EMS ~30 s after the fall; only the no-response path was shown; dashboard's own cost estimate ≈ $2.30/hour per camera.

**Why:** context for follow-up questions about this project and demo.
**How to apply:** reuse these measurements instead of re-deriving; don't assume architecture beyond what the user described. Machine quirks hit during the analysis: [[windows-old-vcruntime]].
