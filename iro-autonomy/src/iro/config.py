"""Configuration: built-in defaults, deep-merged with a TOML file and `--set key=value` overrides.

Every key and its meaning is in configs/iro.toml; DEFAULTS here only keeps the service runnable when
a key is missing from that file.
"""
from __future__ import annotations

import copy
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "backend": {"kind": "pi", "pi_dir": "~/pi_prithiveen", "head_speed": 55},
    "control": {"host": "127.0.0.1", "port": 8770},
    "arbiter": {
        "teleop_hold_s": 30.0,
        "agent_lease_s": 8.0,
        "allow_agent_drive": False,
        "agent_drive_max_speed": 30,
        "agent_drive_max_ms": 800,
        "teleop_drive_max_ms": 1500,
    },
    "perception": {
        "enabled": True,
        "url": "http://127.0.0.1:8765",
        "poll_hz": 10.0,
        "frame_width": 640,
        "frame_height": 480,
        "stale_after_s": 2.0,
    },
    "tracking": {
        "enabled": True,
        "deadband": 0.12,
        "eyes_band": 0.35,
        "step_gain_ms": 260.0,
        "step_ms_min": 70,
        "step_ms_max": 220,
        "min_step_interval_s": 0.7,
        "look_refresh_s": 2.5,
        "max_offset_ms": 1400,
        "lost_recenter_s": 6.0,
        "head_sign": 1,
        "look_sign": 1,
    },
    "reflex": {
        "mirror": True,
        "greet": True,
        "min_confidence": 0.55,
        "scene_gap_s": 4.0,
        "same_emotion_cooldown_s": 20.0,
        "greet_cooldown_s": 120.0,
        "checkin_fallback": True,
        "scenes": {"happy": "happy", "surprise": "ooh", "sad": "comfort", "fear": "comfort",
                   "angry": "comfort", "disgust": "huh", "contempt": "huh", "neutral": ""},
    },
    "decider": {
        "enabled": False,
        "edgewatch_dir": "~/pi_prithiveen/edgewatch",
        "python": "",
        "model_dir": "",
        "precision": "int8",
        "threads": 2,
        "load_timeout_s": 180.0,
        "decide_timeout_s": 20.0,
        "replace_reflex_scenes": True,
        "instructions": "IRO is a small, cute companion robot that only makes sounds and faces. "
                        "Pick what IRO does now for the person.",
        "min_probability": 0.45,
        "unsure": "table",
        "max_age_s": 6.0,
        "min_gap_s": 6.0,
        "emotion_hold_s": 1.0,
        "emotion_min_confidence": 0.5,
        "watching_after_s": 15.0,
        "alone_after_s": 600.0,
        "engaged_min_s": 30.0,
        "situation_cooldown_s": 60.0,
        "log": "~/.local/share/iro/decisions.jsonl",
        "menus": {
            "arrived": ["hello", "happy", "ooh", "shy", "nothing"],
            "happy": ["happy", "laugh", "excited", "cheer", "nothing"],
            "sad": ["comfort", "listen", "shy", "nothing"],
            "angry": ["shy", "comfort", "huh", "nothing"],
            "fear": ["comfort", "listen", "shy", "nothing"],
            "surprise": ["ooh", "surprised", "huh", "excited", "nothing"],
            "disgust": ["huh", "shy", "nothing"],
            "contempt": ["huh", "shy", "nothing"],
            "watching": ["hello", "listen", "ooh", "think", "nothing"],
            "left": ["bye", "sad", "nothing"],
            "alone": ["idle", "tired", "nothing"],
        },
        "never": {
            "sad": ["annoyed", "huff", "no", "laugh", "cheer", "excited"],
            "angry": ["annoyed", "huff", "no", "laugh", "cheer"],
            "fear": ["annoyed", "huff", "no", "laugh", "cheer", "excited", "surprised"],
            "disgust": ["annoyed", "huff"],
            "contempt": ["annoyed", "huff"],
        },
    },
    "sound_direction": {
        "enabled": False,
        "device": "iro_mics",
        "rate": 48000,
        "window_s": 0.128,
        "mic_spacing_m": 0.08,
        "swap_channels": False,
        "band_hz": [300, 3400],
        "min_snr": 3.0,
        "min_rms": 150.0,
        "min_sharpness": 12.0,
        "consistent_windows": 3,
        "consistent_s": 0.6,
        "spread_deg": 20.0,
        "refractory_s": 1.5,
        "turn_min_deg": 20.0,
        "head_deg_per_s": 60.0,
        "max_turn_ms": 1500,
        "only_without_face": True,
        "turn_cooldown_s": 4.0,
    },
    "speech": {
        "enabled": False,
        "ack": True,
        "wake_phrases": ["wake up", "hello iro", "hey iro", "hi iro", "good morning"],
    },
    "bridge": {
        "enabled": True,
        "webhook_url": "http://127.0.0.1:8771/iro",
        "secret_env": "IRO_WEBHOOK_SECRET",
        "secret_file": "~/.config/iro/webhook_secret",
        "sender": "iro-senses",
        "thread_id": "iro",
        "timeout_s": 5.0,
        "reply_timeout_s": 120.0,
        "min_gap_s": 20.0,
        "emotion_hold_s": 3.0,
        "emotion_min_confidence": 0.6,
        "arrival_after_s": 300.0,
        "left_after_s": 5.0,
        "engaged_min_s": 30.0,
        "quiet_after_s": 600.0,
        "speech_min_words": 2,
    },
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_value(raw: str) -> Any:
    """A TOML literal ('true', '30', '"x"', '[1, 2]'), else the bare string."""
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        return raw


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def load(path: str | Path | None = None, overrides: list[str] | tuple = ()) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(Path(path).expanduser(), "rb") as f:
            cfg = deep_merge(cfg, tomllib.load(f))
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override {item!r} is not key=value")
        set_dotted(cfg, key.strip(), parse_value(raw.strip()))
    return anchor_paths(cfg)


# Paths read from where iro was started. The pi backend moves the body service into ~/pi before the
# decider and the bridge are built (service.py), so these are made absolute up front, by load() and by
# Service before it builds the backend. decider.model_dir and decider.python are relative to
# decider.edgewatch_dir instead (LayaProcess), where the Laya worker runs.
START_PATHS = (("backend", "pi_dir"), ("decider", "edgewatch_dir"), ("decider", "log"), ("bridge", "secret_file"))


def absolute(value, base: str | Path | None = None) -> Path:
    """A configured path with ~ expanded, made absolute against base (default: the working directory
    now). No symlinks are resolved and '..' is kept for the OS to follow: resolving would turn a venv's
    bin/python symlink into the base interpreter, without the venv's packages."""
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (Path(base) if base is not None else Path.cwd()) / p


def interpreter(value, base: str | Path) -> Path:
    """decider.python: a bare name (python3) is looked up on PATH, as a shell would; any other relative
    path is relative to base (decider.edgewatch_dir), like decider.model_dir."""
    raw = str(value)
    if not any(sep and sep in raw for sep in (os.sep, os.altsep)) and not raw.startswith("~"):
        return Path(shutil.which(raw) or raw)
    return absolute(raw, base)


def anchor_paths(cfg: dict) -> dict:
    """Make START_PATHS absolute against the working directory now, in place; empty values stay empty."""
    for section, key in START_PATHS:
        node = cfg.get(section)
        if isinstance(node, dict) and node.get(key):
            node[key] = str(absolute(node[key]))
    return cfg


def webhook_secret(cfg: dict) -> str | None:
    """The HMAC secret shared with ZeroClaw's [channels.webhook.senses]: $IRO_WEBHOOK_SECRET, else the
    secret file written by scripts/install_pi.sh."""
    b = cfg.get("bridge", {})
    env = os.environ.get(b.get("secret_env") or "IRO_WEBHOOK_SECRET", "").strip()
    if env:
        return env
    path = b.get("secret_file")
    if path:
        p = Path(path).expanduser()
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip()
            return text or None
    return None
