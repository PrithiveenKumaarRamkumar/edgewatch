# Laya decisions on each emotion model (../handoff/assets/faces_test.mp4)

Laya laya-en-int8; latency scale 1.0; decider menus and rules from the config (C:\Users\TEMP.NUNET.000\Desktop\iro\edgewatch\iro-autonomy\configs\iro.toml).

| model | emotion model | seconds | faces | mean top probability | mean entropy | situations | played (Laya + table) / waited / dropped | scenes played | Laya ms p50 / p95 | mean confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| deepface | deepface-emotion (onnx) | 28.8 | 8 | 0.70 | 0.40 | arrived 3, sad 1 | 4 (3 + 1) / 0 / 0 | happy 3, comfort 1 | 1018 / 1060 | 0.23 |
| fer | fer-plus (onnx) | 28.8 | 8 | 0.84 | 0.23 | arrived 2, watching 1 | 1 (1 + 0) / 1 / 1 | happy 1 | 1119 / 1121 | 0.15 |

Entropy is 0 when the model puts everything on one emotion and 1 when it spreads evenly: the higher it is, the more Laya reads beyond the top word.

## deepface: every decision

| t (s) | situation | emotion scores read | Laya's top 3 | scene | by | outcome | why |
|---|---|---|---|---|---|---|---|
| 0.6 | arrived | happy 95%, neutral 5% | happy 66%, hello 16%, ooh 7% | happy | laya | played | playing happy at level 1 |
| 9.6 | sad | sad 60%, angry 22%, neutral 13% | comfort 38%, nothing 23%, listen 20% | comfort | table | played | Laya unsure (comfort 38%); playing comfort at level 1 |
| 21.6 | arrived | happy 99% | happy 66%, hello 12%, nothing 10% | happy | laya | played | playing happy at level 1 |
| 27.6 | arrived | happy 78%, neutral 20% | happy 61%, hello 13%, nothing 11% | happy | laya | played | playing happy at level 1 |

## fer: every decision

| t (s) | situation | emotion scores read | Laya's top 3 | scene | by | outcome | why |
|---|---|---|---|---|---|---|---|
| 0.6 | arrived | happy 62%, neutral 31%, contempt 7% | happy 55%, hello 19%, ooh 9% | happy | laya | played | playing happy at level 1 |
| 19.2 | watching | neutral 92%, happy 8% | hello 29%, listen 22%, nothing 20% | nothing | laya | waited | Laya unsure (hello 29%) |
| 25.2 | arrived | happy 100% | happy 57%, hello 18%, nothing 11% | happy | laya | dropped | stale: that face left |

Agreement is not accuracy: act the emotions on purpose and note when, to score them.
