---
name: eldercare-fall-camera
description: "User's team builds an AI eldercare fall-detection camera (Jev decision model by TypeSafe AI); measurements of their demo video from 2026-11-05"
metadata:
  type: project
---

The user's team builds an AI eldercare camera for fall detection: rolling 20 s frame buffer; Jev (TypeSafe AI's "decision model") judges how fast someone went down and whether they get up; a second vision model looks closer at ambiguous movement; a voice check-in ("are you okay?") separates a fall from lying down on purpose. edgewatch's fall pipeline is an open, local re-implementation of that idea — see [[edgewatch-project]].

Demo video `VisionLearning_Project.mp4` (team footage of a person — never publish): now in `handoff/assets/`, and edgewatch expects a copy in `~/Downloads/`. Measured 2026-11-05: staged demo with two 4x fast-forward segments (66 s of video ≈ 80.5 s real); dashboard samples ~4 fps; one 0.70 s fall got two estimates (1.00 s and 0.75 s); scene text lagged 4–8 s; voice escalation ~30 s after the fall; only the no-response path shown; dashboard's own cost readout ≈ $2.30/hour per camera.

**Why:** context for questions about the team's project and the demo.
**How to apply:** reuse these measurements instead of re-deriving; don't assume architecture beyond what the user described.
