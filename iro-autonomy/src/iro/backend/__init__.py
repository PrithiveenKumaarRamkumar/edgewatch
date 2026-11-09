"""The hardware behind the body service.

Every backend offers the same small set of calls. Only the body service makes them, so one process
owns the boards. The `pi` backend drives Vaidehi's ~/pi code (the Director, its 25 scenes and the
device drivers). The `sim` backend only logs, for laptops and tests.

  play_scene(name, level, hold)    Director.play
  stop_all()                       Director.stop: motors, sound and scene; eyes to idle
  show_expression(name, level, ms) Eyes.show (EMO:NAME:level:ms)
  look(direction)                  Eyes.look  ("left" | "right" | "center", 3 s on the firmware)
  blink()                          Eyes.blink
  turn_head(speed, ms)             Head.turn  (HEAD:speed,ms; the sign is the motor's)
  lift_to(percent)                 Head.lift_to (LIFT:POS:p)
  drive(left, right, ms)           Wheels.drive (DRIVE:l,r,ms; -100..100; stops by itself after ms)
  stop_wheels()                    Wheels.stop
  head_trim(direction)             teleop , and .: a short head nudge the Director does not undo
  nudge_rest(delta)                Director.nudge_rest   (teleop [ and ])
  set_head_power(percent)          Director.set_head_power (teleop n and m)
  sound_busy() -> bool             SoundPlayer.busy
  muted() -> bool                  sound_busy, or a sound ended less than 0.6 s ago (mics would hear IRO)
  start_listener(on_text) -> bool  mic.listener.Listener; calls on_text(sentence)
  analyze_text(text) -> dict|None  mic.emotion_bank.analyze -> {feeling, scene, level, cue}
  status() -> dict
  close()
"""
from __future__ import annotations


class BackendError(RuntimeError):
    pass


def make_backend(cfg: dict):
    kind = str(cfg.get("backend", {}).get("kind", "pi")).lower()
    if kind == "sim":
        from .sim import SimBackend

        return SimBackend(cfg)
    if kind == "pi":
        from .pi import PiBackend

        return PiBackend(cfg)
    raise BackendError(f"unknown backend.kind {kind!r}: use 'pi' or 'sim'")
