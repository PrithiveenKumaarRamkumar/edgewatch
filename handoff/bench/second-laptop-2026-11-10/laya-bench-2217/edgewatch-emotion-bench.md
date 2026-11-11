# Emotion flavours on faces_test.mp4

| config | detector | model | frames | frames with a face | faces seen | detector ms p50 / p95 | emotion ms p50 | fps (every frame) | emotion changes | check-ins | seconds by emotion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion.yaml | yunet | deepface-emotion (onnx) | 435 | 435 (100%) | 5 | 42.4 / 50.4 | 10.02 | 11.7 | 9 | 1 | happy 12, angry 7, sad 5, neutral 4 |
| emotion_fer.yaml | mediapipe | fer-plus (onnx) | 435 | 435 (100%) | 5 | 9.9 / 11.9 | 5.71 | 23.1 | 5 | 0 | neutral 16, happy 11 |

The first two agree on 15 of 27 seconds where both read a face. Agreement is not accuracy: label the clip to score them.
