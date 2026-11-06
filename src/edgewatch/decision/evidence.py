"""The `state` text OpenJev reads: detector kinematics plus the VLM's description, timestamped.

Every statement carries its time relative to the event, and the description says which frames
it is about, so a stale narrative can never pass for the present (a failure seen in the
original demo, where "no visible fall" stayed on screen while the person was on the floor).
"""
from __future__ import annotations

from ..events import Event


def speed_words(d: dict, ref_hps: float | None) -> str:
    """The descent's speed against this camera's calibration (semantic.direct_motion.fast_peak_hps),
    for decision models that read text: a ModernBERT-class model cannot know what 0.7 or 2.1
    standing heights per second means for a fall."""
    if ref_hps is None:
        return ""
    if d.get("lost_during_descent"):
        return " The person dropped out of the detector's view part-way down, which on this camera happened in falls only."
    peak = d.get("peak_speed_hps")
    if peak is None:
        return ""
    if float(peak) >= ref_hps:
        return (f" That is a fast, sudden drop for this camera: people sitting or lying down on purpose drop at under "
                f"{ref_hps:.2f} standing heights/s.")
    return (f" That is a slow, controlled lowering for this camera: falls here drop at {ref_hps:.2f} standing "
            f"heights/s or faster.")


def detector_summary(event: Event, n_people: int | None = None, speed_ref_hps: float | None = None) -> str:
    d = event.details or {}
    tid = f"person track {event.track_id}" if event.track_id is not None else "a person"
    if event.type == "descent" and d.get("lost_during_descent"):
        return (f"Detector: {tid} was going down when the detector lost them: the top of the body had dropped at "
                f"least {d.get('drop_frac', 0):.0%} of standing height in {d.get('duration_s', 0):.2f}s (from "
                f"{d.get('t_start_rel', 0):+.1f}s to +0.0s), and no person has been recognised there for "
                f"{d.get('missing_for_s', 0):.1f}s since. Detectors often miss people lying curled on the floor."
                + speed_words(d, speed_ref_hps))
    if event.type == "descent":
        return (f"Detector: {tid} went down. The top of the body dropped {d.get('drop_frac', 0):.0%} of standing "
                f"height in {d.get('duration_s', 0):.2f}s (from {d.get('t_start_rel', 0):+.1f}s to "
                f"{d.get('t_end_rel', 0):+.1f}s, peak {d.get('peak_speed_hps', 0):.1f} standing heights/s)."
                + speed_words(d, speed_ref_hps) +
                f" Box now {_shape(d.get('aspect_now'))}, {d.get('h_frac_now', 0):.0%} of standing height.")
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


def motion_context(motion: dict | None, t_now: float, speed_ref_hps: float | None = None) -> str:
    """How the person went down, for checks after the descent itself (rechecks, low posture): without
    it the decision model sees only the present and cannot tell a fall from lying down on purpose."""
    m = motion or {}
    if m.get("t_event") is None or (m.get("peak_speed_hps") is None and not m.get("lost_during_descent")):
        return ""
    when = f"{float(m['t_event']) - t_now:+.1f}s"
    if m.get("lost_during_descent"):
        how = (f"was going down when the detector lost them (the top of the body had dropped at least "
               f"{m.get('drop_frac', 0):.0%} of standing height in {m.get('duration_s', 0):.2f}s)")
    else:
        how = (f"went down: the top of the body dropped {m.get('drop_frac', 0):.0%} of standing height in "
               f"{m.get('duration_s', 0):.2f}s (peak {float(m['peak_speed_hps']):.1f} standing heights/s)")
    return f"Earlier, at {when}, the person {how}." + speed_words(m, speed_ref_hps)


def build_state(scene: str, event: Event | None, vlm_text: str | None, vlm_model: str | None,
                frame_times: list[float], context: str | None = None, max_chars: int = 1200,
                speed_ref_hps: float | None = None) -> str:
    head = f"Home camera '{scene}'. Times are seconds relative to the event at 0.0s."
    det = detector_summary(event, speed_ref_hps=speed_ref_hps) if event is not None else ""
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
