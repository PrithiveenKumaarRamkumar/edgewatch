# Laya decisions on each emotion model (../handoff/assets/faces_test.mp4)

Laya laya-en-int8; latency scale 1.0; decider menus and rules from the config (C:\Users\ramkumar.pri\EmotionBot\edgewatch\iro-autonomy\configs\iro.toml).

| model | emotion model | seconds | faces | mean top probability | mean entropy | situations | played (Laya + table) / waited / dropped | scenes played | Laya ms p50 / p95 | mean confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| deepface | deepface-emotion (onnx) | 28.8 | 5 | 0.71 | 0.36 | arrived 2, sad 1, angry 1 | 4 (2 + 2) / 0 / 0 | happy 2, comfort 2 | 1244 / 1397 | 0.16 |
| fer | fer-plus (onnx) | 28.8 | 5 | 0.86 | 0.20 | arrived 2, watching 1 | 1 (1 + 0) / 1 / 1 | happy 1 | 1305 / 1353 | 0.16 |

Entropy is 0 when the model puts everything on one emotion and 1 when it spreads evenly: the higher it is, the more Laya reads beyond the top word.

## deepface: every decision

| t (s) | situation | emotion scores read | Laya's top 3 | scene | by | outcome | why |
|---|---|---|---|---|---|---|---|
| 0.6 | arrived | happy 100% | happy 69%, hello 15%, nothing 7% | happy | laya | played | playing happy at level 1 |
| 11.4 | sad | sad 51%, neutral 19%, fear 15% | comfort 37%, shy 22%, listen 21% | comfort | table | played | Laya unsure (comfort 37%); playing comfort at level 1 |
| 17.6 | angry | angry 59%, sad 25%, neutral 8% | nothing 34%, comfort 32%, shy 21% | comfort | table | played | Laya unsure (nothing 34%); playing comfort at level 1 |
| 23.6 | arrived | happy 100% | happy 56%, hello 14%, nothing 13% | happy | laya | played | playing happy at level 1 |

## fer: every decision

| t (s) | situation | emotion scores read | Laya's top 3 | scene | by | outcome | why |
|---|---|---|---|---|---|---|---|
| 0.6 | arrived | happy 77%, neutral 19% | happy 61%, hello 15%, nothing 9% | happy | laya | played | playing happy at level 1 |
| 19.2 | watching | neutral 96% | listen 26%, hello 23%, nothing 20% | nothing | laya | waited | Laya unsure (listen 26%) |
| 25.2 | arrived | happy 100% | happy 55%, hello 16%, nothing 12% | happy | laya | dropped | stale: that face left |

Agreement is not accuracy: act the emotions on purpose and note when, to score them.
