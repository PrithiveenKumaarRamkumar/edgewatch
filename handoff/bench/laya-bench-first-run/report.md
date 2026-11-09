# Laya decisions on each emotion model (C:/Users/ramkumar.pri/AppData/Local/Temp/claude/cfb45bbe53f528f3/bea0ccda-20a0-4021-bb1e-d85c8fc49f01/scratchpad/faces_test.mp4)

Laya laya-en-int8; latency scale 1.0; decider menus and rules from the config (C:\Users\ramkumar.pri\iro-autonomy\configs\iro.toml).

| model | emotion model | seconds | faces | mean top probability | mean entropy | situations | played / waited / dropped | scenes played | Laya ms p50 / p95 | mean confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| deepface | deepface-emotion (onnx) | 28.8 | 5 | 0.71 | 0.36 | arrived 2, sad 1, angry 1 | 1 / 3 / 0 | happy 1 | 1625 / 1664 | 0.16 |
| fer | fer-plus (onnx) | 28.8 | 5 | 0.86 | 0.20 | arrived 2, watching 1 | 0 / 3 / 0 | - | 1721 / 1770 | 0.16 |

Entropy is 0 when the model puts everything on one emotion and 1 when it spreads evenly: the higher it is, the more Laya reads beyond the top word.

## deepface: every decision

| t (s) | situation | Laya chose | confidence | scene | outcome | why |
|---|---|---|---|---|---|---|
| 0.6 | arrived | happy | 0.38 | happy | played | playing happy at level 1 |
| 11.4 | sad | comfort | 0.02 | nothing | waited | unsure (confidence 0.02) |
| 17.6 | angry | nothing | 0.04 | nothing | waited | unsure (confidence 0.04) |
| 23.6 | arrived | happy | 0.21 | nothing | waited | unsure (confidence 0.21) |

## fer: every decision

| t (s) | situation | Laya chose | confidence | scene | outcome | why |
|---|---|---|---|---|---|---|
| 0.6 | arrived | happy | 0.26 | nothing | waited | unsure (confidence 0.26) |
| 19.2 | watching | listen | 0.02 | nothing | waited | unsure (confidence 0.02) |
| 25.2 | arrived | happy | 0.20 | nothing | waited | unsure (confidence 0.20) |

Agreement is not accuracy: act the emotions on purpose and note when, to score them.
