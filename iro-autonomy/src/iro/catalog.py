"""What IRO's body can do, as documented in "IRO Software Architecture" (~/pi, Vaidehi's version,
installed 2026-11-02): 25 scenes in scenes.py and 17 eye expressions in the EYES firmware.

The one-line descriptions are written for the agent: they are what a model reads to pick a scene.
"""
from __future__ import annotations

# scene -> what it does (eyes, sound, head / lift), from the architecture document's scene table
SCENES: dict[str, str] = {
    "idle": "calm idle eyes with glances and blinks, little idle noises; head back to centre (holds)",
    "hello": "happy eyes, hello sound, small turn and perk up: a greeting",
    "bye": "mildly happy eyes, bye sound, slow waving shake: a goodbye",
    "yes": "mildly happy eyes, nods down and up: agreeing",
    "no": "mildly cross eyes, slow no-no shake: disagreeing",
    "think": "thinking eyes, tilts and holds: pondering",
    "answer": "talking eyes, small left-right talking moves: 'saying' something",
    "huh": "confused eyes, puzzled tilt: did not understand",
    "listen": "listening eyes, one gentle nod, then holds: paying attention",
    "happy": "happy eyes, perks up with a quick happy wiggle",
    "laugh": "laughing eyes, fast small shakes",
    "cheer": "very excited eyes, lifts up, fast shakes: celebrating",
    "excited": "excited eyes, fast shakes",
    "ooh": "mildly surprised eyes, lifts up a little: interested",
    "shy": "blushing eyes, turns away and lowers a little",
    "surprised": "surprised eyes, lifts up",
    "tired": "tired eyes, head slowly sinks: sleepy or worn out",
    "annoyed": "angry eyes, puffs up, sharp shakes",
    "huff": "huffy eyes, turns away: sulking",
    "sad": "sad eyes, head lowers",
    "comfort": "warm caring eyes, slow caring nod: consoling someone",
    "sleep": "falls asleep: sleepy eyes held, soft yawn, head all the way down, idle noises off",
    "wake": "wakes up: eyes open, hello sound, head back up",
    "tired_mind": "tired eyes, head sinks: mentally exhausted",
    "ack": "a blink and a short boop: 'I heard you'",
}

# Director.play(..., hold=True) for these: they stay until the next scene (architecture doc 4.3)
HOLD_SCENES = frozenset({"idle", "listen", "sleep", "wake"})

# EYES firmware expressions (EMO:NAME[:level[:ms]])
EXPRESSIONS: tuple[str, ...] = (
    "IDLE", "HAPPY", "SAD", "TIRED", "EXCITED", "COMFORT", "ANGRY", "HUFF", "SHY", "SURPRISED", "LAUGH",
    "CONFUSED", "THINKING", "TALKING", "LISTENING", "SLEEP", "WAKE",
)

# scenes.py LEVEL_TIME: levels 1-3 make moves and scenes shorter or longer
LEVEL_TIME = {1: 0.7, 2: 1.0, 3: 1.4}

# How long a scene keeps the head busy, in seconds at level 2. The Director does not report when a
# scene ends, so the body service estimates it; tracking waits this long before moving the head.
SCENE_SECONDS: dict[str, float] = {"ack": 0.8, "idle": 1.0, "listen": 1.5, "sleep": 4.0, "wake": 4.0}
DEFAULT_SCENE_SECONDS = 3.5


def scene_seconds(name: str, level: int) -> float:
    return SCENE_SECONDS.get(name, DEFAULT_SCENE_SECONDS) * LEVEL_TIME.get(level, 1.0)


# deepface's seven emotions (edgewatch's EMOTIONS order), plus FER-Plus's contempt
# (edgewatch branch local-cpu-emotion-fer, configs/emotion_fer.yaml)
FACE_EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral", "contempt")
