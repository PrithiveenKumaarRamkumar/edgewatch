"""Laya's answers on evidence built the way the pipeline builds it: the table in docs/LOCAL.md
("What it answers right on this footage, zero-shot"). Re-run it after changing the questions, the
evidence wording, or the checkpoint (e.g. a fine-tuned one).

  python scripts/laya_probe.py                      # fp32, speed words on, questions as in questions.yaml
  python scripts/laya_probe.py --precision int8 --no-speed-words --ab

--ab asks the noul questions as two-option choices with neutral keys (Laya's model-card advice when
noul answers look stuck). Needs `python -m edgewatch laya install` first. Run from the repo root.
"""
from __future__ import annotations

import argparse
import time

from edgewatch.config import Settings
from edgewatch.decision.evidence import build_state, motion_context
from edgewatch.decision.laya import LayaModel
from edgewatch.events import Event

# descent measurements as the detector reports them (the demo's fall and sit-down)
FALL = {"drop_frac": 0.66, "duration_s": 0.70, "t_start_rel": -0.7, "t_end_rel": 0.0, "peak_speed_hps": 2.1,
        "aspect_now": 1.4, "h_frac_now": 0.34}
FALL_LOST = {"drop_frac": 0.41, "duration_s": 0.55, "t_start_rel": -0.55, "lost_during_descent": True,
             "missing_for_s": 1.2, "peak_speed_hps": 0.72}
SIT = {"drop_frac": 0.48, "duration_s": 1.30, "t_start_rel": -1.3, "t_end_rel": 0.0, "peak_speed_hps": 0.62,
       "aspect_now": 0.8, "h_frac_now": 0.52}
SEEN = {"lying": "Person lying down, on the floor.", "sit_floor": "Person sitting, on the floor.",
        "sit_chair": "Person sitting, not on the floor.", "stand": "Person standing, not on the floor."}
YES_NO = {"person_present": ("a person is visible", "nobody is visible"),
          "on_floor": ("the person is on the floor", "the person is not on the floor"),
          "fell": ("the person fell down by accident", "the person did not fall"),
          "needs_help": ("the person looks hurt or in need of help", "the person looks fine")}
VLM = "lfm25-vl-450m-ort-q4-vq8"
TIMES = [-1.5, 0.0, 1.0]


def cases(ref: float | None) -> list[tuple[str, str]]:
    out = []
    for name, det, seen in (("fall, fast", FALL, "lying"), ("fall, lost from view", FALL_LOST, "lying"),
                            ("sit-down, VLM: on the floor", SIT, "sit_floor"),
                            ("sit-down, VLM: on a chair", SIT, "sit_chair")):
        out.append((name, build_state("home", Event("descent", 10.0, 1, det), SEEN[seen], VLM, TIMES, None, 1200,
                                      speed_ref_hps=ref)))
    out.append(("got back up", build_state("home", Event("rose_up", 50.0, 1, {"low_for_s": 37, "h_frac": 1.0}),
                                           SEEN["stand"], VLM, TIMES, None, 1200, speed_ref_hps=ref)))
    for name, det, seen in (("recheck 12 s after the fall", FALL, "lying"),
                            ("recheck 12 s after the sit-down", SIT, "sit_floor")):
        ctx = motion_context({**det, "t_event": 10.0}, 22.0, ref)
        out.append((name, build_state("home", Event("recheck", 22.0, 1, {"since_open_s": 12, "aspect": 1.4}),
                                      SEEN[seen], VLM, [0.0], ctx, 1200, speed_ref_hps=ref)))
    return out


def as_choice(questions: dict) -> dict:
    out = {}
    for k, q in questions.items():
        if q["type"] == "noul" and k in YES_NO:
            yes, no = YES_NO[k]
            out[k] = {"type": "choice", "instructions": q["instructions"],
                      "criteria": {"A": f"yes, {yes}", "B": f"no, {no}"}}
        else:
            out[k] = q
    return out


def p_yes(a: dict) -> float:
    return a["noul"] if a["type"] == "noul" else a["probabilities"]["A"]


def top(a: dict) -> str:
    return max(a["probabilities"], key=a["probabilities"].get)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--precision", default="fp32", choices=["fp32", "int8"])
    ap.add_argument("--model-dir", default="models/laya/en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-speed-words", action="store_true")
    ap.add_argument("--ab", action="store_true", help="noul questions as A/B choices")
    args = ap.parse_args()

    s = Settings.load("configs/local.yaml")
    qs = s.questions["questions"]
    qs = as_choice(qs) if args.ab else qs
    ref = None if args.no_speed_words else float(s.pipeline["semantic"]["direct_motion"]["fast_peak_hps"])
    m = LayaModel(args.model_dir, args.precision, threads=args.threads)
    print(f"{m.path.name}, speed words {'off' if ref is None else f'on ({ref})'}, "
          f"noul {'as A/B choices' if args.ab else 'as asked'}\n")
    print(f"{'case':32s} {'fell':>5s} {'floor':>6s} {'help':>5s} {'person':>7s}  posture   descent        concern")
    for name, state in cases(ref):
        t = time.perf_counter()
        a = m.predict(state, qs)["answers"]
        print(f"{name:32s} {p_yes(a['fell']):5.2f} {p_yes(a['on_floor']):6.2f} {p_yes(a['needs_help']):5.2f} "
              f"{p_yes(a['person_present']):7.2f}  {top(a['posture']):9s} {top(a['descent']):14s} "
              f"{a['concern']['score']:.2f}   [{time.perf_counter() - t:.1f} s]", flush=True)


if __name__ == "__main__":
    main()
