"""Configuration: YAML files under configs/, ${ENV} expansion, and --set overrides."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def find_root() -> Path:
    """The repo root: $EDGEWATCH_HOME, else the nearest parent of the CWD holding
    configs/models.yaml, else the checkout this file lives in."""
    env = os.environ.get("EDGEWATCH_HOME")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd().resolve()
    for p in (cwd, *cwd.parents):
        if (p / "configs" / "models.yaml").exists():
            return p
    return Path(__file__).resolve().parents[2]


def expand_env(value: Any) -> Any:
    """Replace ${VAR} and ${VAR:-default} in every string of a nested structure."""
    if isinstance(value, str):
        out = _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
        return None if out == "" and _ENV.fullmatch(value) else out
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return expand_env(yaml.safe_load(f) or {})


def load_with_base(path: Path, _depth: int = 0) -> dict:
    """A YAML file with an optional `base: other.yaml` (relative to it), deep-merged underneath."""
    data = load_yaml(path)
    base = data.pop("base", None)
    if base and _depth < 5:
        data = deep_merge(load_with_base(Path(path).parent / base, _depth + 1), data)
    return data


def get(d: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def set_dotted(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    """'semantic.vlm=qwen3-vl-2b-q4' -> ('semantic.vlm', 'qwen3-vl-2b-q4'); values are YAML-typed."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ValueError(f"override {text!r} is not key=value")
    return key.strip(), yaml.safe_load(raw)


class Settings:
    """All configuration for one run: pipeline, model registry and questions."""

    def __init__(self, pipeline: dict, models: dict, questions: dict, root: Path):
        self.pipeline = pipeline
        self.models = models
        self.questions = questions
        self.root = root

    @classmethod
    def load(cls, pipeline_path: str | Path | None = None, overrides: list[str] | tuple = (),
             root: Path | None = None) -> "Settings":
        root = root or find_root()
        p = Path(pipeline_path) if pipeline_path else root / "configs" / "pipeline.yaml"
        if not p.is_absolute() and not p.exists():
            p = root / p
        pipeline = load_with_base(p)
        for item in overrides:
            key, value = parse_override(item)
            set_dotted(pipeline, key, value)
        models = load_yaml(root / "configs" / "models.yaml")
        qpath = pipeline.get("questions_file") or root / "configs" / "questions.yaml"
        questions = load_yaml(root / qpath if not Path(qpath).is_absolute() else qpath)
        return cls(pipeline, models, questions, root)

    def path(self, p: str | Path | None) -> Path | None:
        if p is None:
            return None
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def vlm_spec(self, name: str) -> dict:
        vlms = self.models.get("vlms", {})
        if name not in vlms:
            raise KeyError(f"unknown VLM {name!r}; known: {', '.join(sorted(vlms))}")
        return dict(vlms[name], name=name)
