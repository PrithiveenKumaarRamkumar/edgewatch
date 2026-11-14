# The user's requests on 2026-11-14, word for word

On the second laptop, after IRO's per-file tables were pushed (`iro-vision-bench` 7dbcba5, merged into this branch
as 22f8f13).

1. The public dashboard and the report:
   > At C:\Users\ramkumar.pri\Downloads\IRO a local doc has been created and a html dashboard for interactive
   > visualization has been created based on the reported pi numbers. I want you to create a github pages of the html
   > at https://github.com/PrithiveenKumaarRamkumar/EdgeCNNLatency.git and link it to that docx report and I want you
   > to add in this in the report:

   With it, pasted: the record of the multiple-choice dialog of 2026-11-13 (its three selections, then the three
   questions with their options), and the questions as they were then put again in plain text. Trailing spaces and
   repeated blank lines are removed:

   ```text
   │ ● Q1, face detector for IRO? Measured on IRO in real time (30 fps, 1 thread, faces / eldercare clip): YuNet 0.7 + FER-Plus used 57% / 47% of a core and skipped no frames. RetinaFace 0.7 used 102% / 92% and skipped frames. MediaPipe was cheapest (36% / 29%) but only finds faces out to about 1 m. On WIDER at 320 px, YuNet and RetinaFace are about equal.

      → YuNet 0.7 default (Recommended)

   │ ● Q2, pipeline settings and frame rate? On IRO, 1 OpenCV thread used 21–28% less CPU than 2, with no skipped frames. YuNet 0.7 + FER-Plus takes about half a core at 30 fps. Inside the pipeline's thread, the person check (97 ms a call) made it skip 7–10% of frames. IRO ran at its 85 °C limit with no fan. All options share opencv_threads=1, min_face_px=34, and the YOLOv8n 320 person check on 1 thread in a thread of its own.

      → Those + camera.fps=15 now (Recommended)

   │ ● Q3, emotion model? On IRO, FER-Plus (3.64 ms) and deepface (3.96 ms) cost the same per face, so speed no longer separates them. FER-Plus is far more accurate: 92.1% vs 69.5% on faces where both answer keys agree. It is also well calibrated, with error 0.044 vs 0.274 on FER+ labels. But it misses about a third of sad faces by FER+'s labels.

      → Keep both switchable

   · Q1, face detector for IRO? Measured on IRO in real time (30 fps, 1 thread, faces / eldercare clip): YuNet 0.7 + FER-Plus used 57% / 47% of a core and skipped no frames. RetinaFace 0.7 used 102% / 92% and skipped frames. MediaPipe was cheapest (36% / 29%) but only finds faces out to about 1 m. On WIDER at 320 px, YuNet and RetinaFace are about equal. (YuNet 0.7 default (Recommended) / RetinaFace 0.7 default / Keep MediaPipe)

   · Q2, pipeline settings and frame rate? On IRO, 1 OpenCV thread used 21–28% less CPU than 2, with no skipped frames. YuNet 0.7 + FER-Plus takes about half a core at 30 fps. Inside the pipeline's thread, the person check (97 ms a call) made it skip 7–10% of frames. IRO ran at its 85 °C limit with no fan. All options share opencv_threads=1, min_face_px=34, and the YOLOv8n 320 person check on 1 thread in a thread of its own. (Those + camera.fps=15 now (Recommended) / Those, rate limiter later / Those, 30 fps, fit a fan)

   · Q3, emotion model? On IRO, FER-Plus (3.64 ms) and deepface (3.96 ms) cost the same per face, so speed no longer separates them. FER-Plus is far more accurate: 92.1% vs 69.5% on faces where both answer keys agree. It is also well calibrated, with error 0.044 vs 0.274 on FER+ labels. But it misses about a third of sad faces by FER+'s labels. (FER-Plus, retire deepface (Recommended) / Keep both switchable / deepface by default)

   Here are the three questions again, as plain text so you can answer in your own words. IRO's numbers are from today's run, which was heat-throttled throughout.

   1. Which face detector should IRO use?

   In real time on IRO (30 fps, 1 thread, faces / eldercare clip), each setup uses this much of one CPU core:

   ┌──────────────────────────────────────┬────────────────────────┬─────────────────────────┬───────────┐

   │                Setup                 │ CPU, faces / eldercare │     Frames skipped      │   Reach   │

   ├──────────────────────────────────────┼────────────────────────┼─────────────────────────┼───────────┤

   │ YuNet 0.7 + FER-Plus                 │ 57% / 47%              │ none                    │ about 2 m │

   ├──────────────────────────────────────┼────────────────────────┼─────────────────────────┼───────────┤

   │ RetinaFace 0.7 + FER-Plus            │ 102% / 92%             │ some, on the faces clip │ about 2 m │

   ├──────────────────────────────────────┼────────────────────────┼─────────────────────────┼───────────┤

   │ MediaPipe + FER-Plus (today's setup) │ 36% / 29%              │ none                    │ about 1 m │

   └──────────────────────────────────────┴────────────────────────┴─────────────────────────┴───────────┘

   On face photos at IRO's working size, YuNet and RetinaFace find about the same share of faces. RetinaFace is clearly better only on turned faces, and only at 640 px, where it costs far more.

   - a. YuNet at 0.7 by default, RetinaFace as the fallback, drop MediaPipe (my recommendation)

   - b. RetinaFace at 0.7 by default

   - c. Keep MediaPipe

   2. Settings and frame rate

   Every option below also includes 1 OpenCV thread, a 34 px minimum face size, and the person check in a thread of its own:

   - 1 thread used 21–28% less CPU than 2 on IRO, and skipped nothing.

   - The person check takes 97 ms a call. Inside the main loop it made YuNet skip 7–10% of frames.

   - CPU isn't the limit: YuNet + FER-Plus takes about half a core at 30 fps. Heat is: IRO sat at its 85 °C limit with no fan.

   Options:

   - a. Set the camera to 15 fps now. It's a config change, and it halves vision's CPU and heat. (my recommendation)

   - b. Keep 30 fps, and add a detection-rate limiter in the companion branch (faces at 10–15 Hz, emotions at 8 Hz).

   - c. Keep 30 fps, and fix the heat in hardware with a fan and the official 27 W supply.

   3. Which emotion model should IRO use?

   - Speed: on IRO, FER-Plus (3.64 ms) and deepface (3.96 ms) cost the same per face, so it no longer separates them.

   - Accuracy: FER-Plus scores 92.1% against deepface's 69.5% on faces where both sets of human labels agree.

   - Confidence: FER-Plus's confidence matches how often it's right; deepface is overconfident, making 424 "fear" calls for 83 fearful faces.

   - The trade-off: FER-Plus misses about a third of sad faces.

   Options:

   - a. Keep FER-Plus and retire deepface (my recommendation)

   - b. Keep both, switchable as today

   - c. Use deepface by default
   ```
2. After Claude pointed out that the paste's answer to question 3, "Keep both switchable", differed from the
   plain-text answer of 2026-11-13, "3a" (`2026-11-13-iro-connected.md`, item 10):
   > mismatch to settle: confirm option "Keep both switchable"

## Claude's readings, and what was done

- **The dashboard is public.** The user's `IRO_RPi5_Interactive_Benchmarks.html` went, unchanged, to `index.html`
  on `main` of `PrithiveenKumaarRamkumar/EdgeCNNLatency`, a public repo (commit 30c09ab, with a README and
  `.nojekyll`). It was committed under the GitHub noreply address, so the university email isn't published.
  - Before publishing, Claude checked that the page holds no personal details and sends no data anywhere, and that
    all 22 of its rows match `bench/vision-bench-2026-11-12/pi-2026-11-13/tables.md`.
  - The user then switched GitHub Pages on (main, root). On 2026-11-14
    https://prithiveenkumaarramkumar.github.io/EdgeCNNLatency/ served the same bytes.
- **The report** (`IRO_RPi5_Report_with_Interactive_Companion.docx`, the user's, kept outside the repo) got:
  - a "Public dashboard" link at the top;
  - "Open the public dashboard" under "Public dashboard destination", whose "Publication status" line now says the
    page is live;
  - the paste, word for word, as a new section before "Interactive visualization companion": "Consensus questions
    (November 13, 2026)". Its table is in Courier New, so the columns line up.

  It passed the docx skill's schema check against the original, and its pages were checked as Word renders them.
- **Question 3 is 3b: keep both emotion models, switchable as today.** deepface isn't retired.
  - The installer's default stays FER-Plus: `IRO_EMOTION` defaults to `fer` in `iro-autonomy/scripts/install_pi.sh`.
  - `IRO_EMOTION=deepface` picks deepface.
  - It is recorded in `docs/VISION_BENCH.md`, sections 3, 6 and 7.
- **Claude's reading:** questions 1 and 2 still hold for both models. So the agreed detector and pipeline settings
  go into both emotion profiles, `configs/emotion_fer.yaml` and `configs/emotion.yaml`.
