"""Facial emotion recognition on a live camera, streamed like the fall profile (configs/emotion.yaml).

camera -> face detector (YuNet, or Haar like the facial_reaction project) -> face tracks ->
deepface's emotion model on ONNX Runtime (no TensorFlow) -> smoothed per-face emotions -> events,
spoken check-ins on sustained negative emotion, dashboard (web/emotion.html), logs.

  python -m edgewatch --config configs/emotion.yaml emotion install
  python -m edgewatch --config configs/emotion.yaml emotion run --source 0    # http://127.0.0.1:8765/
"""
