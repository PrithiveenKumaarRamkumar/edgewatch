"""Labelled data for the benchmark.

samples.jsonl, one keyframe set per line (paths relative to the file):
  {"id": "fall-01", "images": ["frames/a.jpg", "frames/b.jpg", "frames/c.jpg"], "times": [-1.6, -0.5, 1.0],
   "labels": {"fell": true, "on_floor": true, "posture": "lying"}, "context": "optional detector text",
   "tags": ["fall"]}
Labels use the question ids of configs/questions.yaml: true/false for noul, an option name for
choice, a level index for score. Leave out what cannot be judged from the frames.

clips.jsonl, one video per line:
  {"id": "fall", "video": "clips/fall.mp4", "events": [{"type": "fall", "t_start": 12.4, "t_end": 13.1}],
   "expect_incident": true}
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..util import read_jsonl


@dataclass
class Sample:
    id: str
    images: list[Path]
    times: list[float]
    labels: dict
    context: str | None = None
    tags: list[str] = field(default_factory=list)

    def jpegs(self) -> list[bytes]:
        return [p.read_bytes() for p in self.images]


@dataclass
class Clip:
    id: str
    video: Path
    events: list[dict]
    expect_incident: bool | None = None
    tags: list[str] = field(default_factory=list)


def load_samples(path: str | Path) -> list[Sample]:
    path = Path(path)
    out = []
    for r in read_jsonl(path):
        imgs = [path.parent / p for p in (r.get("images") or [r["image"]])]
        missing = [str(p) for p in imgs if not p.exists()]
        if missing:
            raise FileNotFoundError(f"{path}: sample {r.get('id')} is missing {missing[0]}")
        n = len(imgs)
        times = r.get("times") or [float(i - (n - 1)) for i in range(n)]
        out.append(Sample(str(r.get("id", len(out))), imgs, [float(t) for t in times], r.get("labels", {}),
                          r.get("context"), r.get("tags", [])))
    return out


def filter_tags(samples: list[Sample], tags: list[str] | None) -> list[Sample]:
    """Samples carrying any of the tags (all samples when tags is empty)."""
    if not tags:
        return samples
    want = set(tags)
    return [s for s in samples if want & set(s.tags)]


def load_clips(path: str | Path) -> list[Clip]:
    path = Path(path)
    return [Clip(str(r["id"]), path.parent / r["video"], r.get("events", []), r.get("expect_incident"), r.get("tags", []))
            for r in read_jsonl(path)]
