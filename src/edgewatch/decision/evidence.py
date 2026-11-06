"""The `state` text OpenJev reads: detector kinematics plus the VLM's description, timestamped.

Every statement carries its time relative to the event, and the description says which frames
it is about, so a stale narrative can never pass for the present (a failure seen in the
original demo, where "no visible fall" stayed on screen while the person was on the floor).
"""
from __future__ import annotations

from ..events import Event


def detector_summary(event: Event, n_people: int | None = None) -> str:
    d = event.details or {}
    tid = f"person track {event.track_id}" if event.track_id is not None else "a person"
    if event.type == "descent" and d.get("lost_during_descent"):
        return (f"Detector: {tid} was going down when the detector lost them: the top of the body had dropped at "
                f"least {d.get('drop_frac', 0):.0%} of standing height in {d.get('duration_s', 0):.2f}s (from "
                f"{d.get('t_start_rel', 0):+.1f}s to +0.0s), and no person has been recognised there for "
                f"{d.get('missing_for_s', 0):.1f}s since. Detectors often miss people lying curled on the floor.")
    if event.type == "descent":
        return (f"Detector: {tid} went down. The top of the body dropped {d.get('drop_frac', 0):.0%} of standing "
                f"height in {d.get('duration_s', 0):.2f}s (from {d.get('t_start_rel', 0):+.1f}s to "
                f"{d.get('t_end_rel', 0):+.1f}s, peak {d.get('peak_speed_hps', 0):.1f} standing heights/s). "
                f"Box now {_shape(d.get('aspect_now'))}, {d.get('h_frac_now', 0):.0%} of standing height.")
    if event.type == "low_posture":
        return (f"Detector: {tid} has been low for {d.get('low_for_s', 0):.0f}s: box {_shape(d.get('aspect'))}, "
                f"{_frac(d.get('h_frac'))} standing height.")
    if event.type == "long_lie":
        return f"Detector: {tid} has stayed low for {d.get('low_for_s', 0):.0f}s without getting up."
    if event.type == "rose_up":
        return (f"Detector: {tid} got back up after being low for {d.get('low_for_s', 0):.0f}s; "
                f"height back to {d.get('h_frac', 0):.0%} of standing height.")
    if event.type == "recheck":
        return f"Detector: follow-up check {d.get('since_open_s', 0):.0f}s after the incident opened. " + \
               (f"Current box {_shape(d.get('aspect'))}." if d.get("aspect") is not None else "")
    if event.type == "query":
        return "On-demand check requested by the user."
    people = f" {n_people} person(s) detected." if n_people is not None else ""
    return f"Detector: {event.type}.{people}"


def _shape(aspect) -> str:
    if aspect is None:
        return "of unknown shape"
    return f"wider than tall (w/h {aspect:.2f})" if aspect >= 1.0 else f"taller than wide (w/h {aspect:.2f})"


def _frac(f) -> str:
    return "unknown" if f is None else f"{f:.0%} of"


def build_state(scene: str, event: Event | None, vlm_text: str | None, vlm_model: str | None,
                frame_times: list[float], context: str | None = None, max_chars: int = 1200) -> str:
    head = f"Home camera '{scene}'. Times are seconds relative to the event at 0.0s."
    det = detector_summary(event) if event is not None else ""
    ctx = context.strip() if context else ""
    times = ", ".join(f"{t:+.1f}s" for t in frame_times)
    vis = ""
    if vlm_text:
        vis = f"Vision model {vlm_model} on frames at {times}: " + " ".join(vlm_text.split())
    fixed = "\n".join(x for x in (head, det, ctx) if x)
    room = max_chars - len(fixed) - 1
    if vis and len(vis) > room:
        vis = vis[:max(0, room - 3)].rstrip() + "..."
    return "\n".join(x for x in (fixed, vis) if x)
