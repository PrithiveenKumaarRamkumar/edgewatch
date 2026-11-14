# The user's requests when IRO was connected (2026-11-13), word for word

On the second laptop, after the vision benchmark's fixes for the Pi run were committed (04dc88b).

1. When IRO was connected:
   > iro is now connected using connect.raspberrypi.com and we are connected in the same network. The existing
   > architecture illustrated at C:\Users\ramkumar.pri\Downloads\IRO_Architecture_pi 1.pdf is in /home/irorobo/pi
   > folder. Make sure to create a copy of the pi folder and name it pi_prithiveen and make all the development on
   > pi_prithiveen so that it does not disturb the existing working architecture
2. After the copy was made and checked:
   > put the copy under git and also ~/pi2 with the untouched files as the first commit (and any other relevant
   > information for the next claude session from another system) of the next branch we were speaking about
   > earlier for developing IRO as a companion and yes proceed to set up the vision benchmark in ~/pi_prithiveen
3. Straight after:
   > don't use IRO's git use the git in this laptop only to commit and push to my repo
4. After IRO had stopped answering during a transfer and come back from a fresh boot:
   > I just reconnected with iro now

## How Claude read them (the user can overrule any of these)

- **The branch** is `iro-companion`, made from `iro-vision-bench`, the newest branch, so it carries the benchmark
  and `iro-autonomy/`.
- **"Under git" means this repo, on the laptop.** `~/pi_prithiveen` and `~/pi2` on IRO have no `.git`. Their files
  are in `iro-robot/`, and `~/pi2` itself was only read, never changed.
- **"Untouched"** means byte-identical to IRO's files, without Python's caches and the 107 MB Vosk model. Weights
  stay out of git, and the model's checksums are in `iro-robot/`.
- **"Does not disturb"** also covers `~/robot-venv`, which sits outside `~/pi` but runs it, and the ESP32
  firmware, which every version shares: nothing is installed into the first, and nothing is flashed without
  asking.
- **The benchmark** goes in `~/pi_prithiveen/vision-bench/` instead of the runbook's `~/vision-bench/`. Its code
  goes over with `git archive` from the laptop instead of a `git clone` on IRO.

## Later the same day, word for word

5. After the setup and smoke test, when Claude advised a fan and the 27 W supply first:
   > I have reoriented the robot such that the air ventilation is good on the internal circuit. start the full run now
6. During the run:
   > commit the tetrahedra drawing and keep the remote branch up to date with the work and then keep going with the
   > IRO vision bench as it is important for getting our answers to continue with development of IRO companion
7. With the results committed (27dcdf5 had just been pushed):
   > before pushing run /codex:adversarial-review
8. After Codex was blocked again:
   > proceed to push
9. After declining the multiple-choice dialog for questions 1–3:
   > ask me the questions again
10. The answers to section 7's questions 1–3 of `docs/VISION_BENCH.md`, given with IRO's numbers and three options
    each:
    > 1a, 2a, 3a

    1a: YuNet 0.7 by default, RetinaFace 0.7 as the fallback, MediaPipe dropped. 2a: `opencv_threads=1`,
    `min_face_px=34`, the person check in a thread of its own, and `camera.fps=15` now. 3a: keep FER-Plus and retire
    deepface.

    **Question 3 changed on 2026-11-14 to 3b,** keeping both emotion models, switchable as today. The declined
    dialog had selected "Keep both switchable", and the user confirmed it: see
    [`2026-11-14-dashboard-and-question-3.md`](2026-11-14-dashboard-and-question-3.md).
