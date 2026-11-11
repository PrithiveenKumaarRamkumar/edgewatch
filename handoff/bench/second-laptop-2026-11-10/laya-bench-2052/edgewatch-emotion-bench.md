# Emotion flavours on faces_test.mp4

| config | detector | model | frames | frames with a face | faces seen | detector ms p50 / p95 | emotion ms p50 | fps (every frame) | emotion changes | check-ins | seconds by emotion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion.yaml | yunet | deepface-emotion (onnx) | 435 | 435 (100%) | 5 | 42.8 / 50.9 | 9.80 | 11.5 | 9 | 1 | happy 12, angry 7, sad 5, neutral 4 |
| emotion_fer.yaml | mediapipe | fer-plus (onnx) | 435 | 435 (100%) | 5 | 10.1 / 13.1 | 5.93 | 22.4 | 5 | 0 | neutral 16, happy 11 |

The first two agree on 15 of 27 seconds where both read a face. Agreement is not accuracy: label the clip to score them.
