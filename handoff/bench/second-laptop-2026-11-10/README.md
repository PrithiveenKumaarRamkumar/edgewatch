# Second laptop: the setup checks of 2026-11-10

The same model as the first laptop (Surface Laptop 3, i7-1065G7, 4 cores / 8 threads, Windows 11,
Python 3.14.10), so its numbers compare like for like. Balanced power plan, on battery, and Chrome
kept 40-70% of the CPU busy throughout. Charge and load were read just before each run.

| Run | When | Power, CPU load | What |
|---|---|---|---|
| [`laya-check-fp32.txt`](laya-check-fp32.txt) | 20:39 | battery 86%, 73% busy | `edgewatch laya check --model laya-en-fp32 --limit 3`: **PASS** (12 of 12 rows equal to the official laya 0.3.4, max logit difference 1.3e-05) |
| `iro doctor` (output not saved) | 20:46-20:52 | battery 81-78%, 59-62% busy | Laya int8, 2 threads: 1.17-1.40 s per decision |
| [`laya-bench-2052/`](laya-bench-2052/report.md) | 20:52 | battery 78%, 43% busy | `python -m iro --set 'decider.edgewatch_dir=".."' laya-bench --video ../handoff/assets/faces_test.mp4` |
| [`laya-bench-2217/`](laya-bench-2217/report.md) | 22:17 | battery 40%, 45% busy | the same command, run again |

Results next to the first laptop's (on battery at about 49%, [`../laya-bench-first-run/`](../laya-bench-first-run/report.md)):

| | First laptop | Second laptop, 20:52 | Second laptop, 22:17 |
|---|---|---|---|
| deepface: detector ms p50 / p95, emotion ms p50, fps | 42.7 / 83.6, 9.78, 11.5 | 42.8 / 50.9, 9.80, 11.5 | 42.4 / 50.4, 10.02, 11.7 |
| FER-Plus: detector ms p50 / p95, emotion ms p50, fps | 10.3 / 15.2, 5.80, 21.0 | 10.1 / 13.1, 5.93, 22.4 | 9.9 / 11.9, 5.71, 23.1 |
| Laya ms p50 / p95 (deepface states) | 1625 / 1664; 5928 / 6405 with the CPU busy ([`laptop-speed`](../laya-bench-laptop-speed/report.md)) | 1244 / 1397 | 1356 / 1368 |
| Laya ms p50 / p95 (FER states) | 1721 / 1770; 5959 / 6062 with the CPU busy | 1305 / 1353 | 1368 / 1373 |
| Laya's answers (top three, with probabilities) | | identical to the first laptop's, situation by situation | identical |
| Outcome with today's gate (45%, table fallback) | its saved runs predate the fallback or had Laya at ~6 s, so their counts differ | deepface: 4 played (2 by Laya, 2 by the table), none dropped. FER: 1 played, 1 waited (Laya unsure), 1 dropped as stale | identical to 20:52 |

Each folder holds `report.md`, `laya-bench.json`, the decisions per emotion model and
`edgewatch-emotion-bench.md`. The `states.jsonl` files (about 0.5 MB per run) are not copied; rerun
the command to get them.
