"""Paths in the config mean what they meant where iro was started. The pi backend moves the body service
into ~/pi before the decider is built, and the Laya worker runs in decider.edgewatch_dir, so a relative
path must be read once, up front: decider.edgewatch_dir = ".." from iro-autonomy/ (handoff/README.md)."""
import os
from pathlib import Path

from conftest import make_cfg

from iro import config
from iro.decider import LayaProcess
from iro.service import Service


def test_relative_paths_are_read_where_iro_was_started(tmp_path, monkeypatch):
    here = tmp_path / "edgewatch" / "iro-autonomy"
    here.mkdir(parents=True)
    monkeypatch.chdir(here)
    cfg = config.load(None, ['decider.edgewatch_dir=".."', 'decider.log="logs/decisions.jsonl"',
                             'bridge.secret_file="secret"', 'backend.pi_dir="pi"'])
    start = Path.cwd()
    assert Path(cfg["decider"]["edgewatch_dir"]) == start / ".."
    assert Path(cfg["decider"]["log"]) == start / "logs" / "decisions.jsonl"
    assert Path(cfg["bridge"]["secret_file"]) == start / "secret"
    assert Path(cfg["backend"]["pi_dir"]) == start / "pi"
    assert Path(config.load(None)["decider"]["edgewatch_dir"]) == Path.home() / "pi_prithiveen" / "edgewatch"
    assert config.load(None, ['decider.log=""'])["decider"]["log"] == ""  # off stays off


def test_the_model_and_an_explicit_python_are_relative_to_edgewatch(tmp_path, monkeypatch):
    ew = tmp_path / "edgewatch"
    (ew / "iro-autonomy").mkdir(parents=True)
    monkeypatch.chdir(ew / "iro-autonomy")
    laya = LayaProcess(make_cfg(**{"decider.edgewatch_dir": str(ew), "decider.model_dir": "models/laya/en",
                                   "decider.python": "venv/bin/python"}))
    assert Path(laya.model_dir) == ew / "models" / "laya" / "en"  # as edgewatch's own configs/models.yaml writes it
    assert Path(laya.python) == ew / "venv" / "bin" / "python"
    assert Path(laya.cwd) == ew


def test_a_relative_edgewatch_dir_from_the_iro_folder(tmp_path, monkeypatch):
    ew = tmp_path / "edgewatch"
    (ew / "iro-autonomy").mkdir(parents=True)
    monkeypatch.chdir(ew / "iro-autonomy")
    laya = LayaProcess(make_cfg(**{"decider.edgewatch_dir": ".."}))
    assert os.path.samefile(laya.cwd, ew)
    assert Path(laya.model_dir) == Path(laya.cwd) / "models" / "laya" / "en"
    assert Path(laya.python).parent.parent == Path(laya.cwd) / ".venv"  # <edgewatch>/.venv/bin/python
    assert all(Path(p).is_absolute() for p in (laya.cwd, laya.model_dir, laya.python))


def test_a_bare_python_name_is_found_on_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config.shutil, "which", lambda name: "/opt/py/bin/python3" if name == "python3" else None)
    assert Path(LayaProcess(make_cfg(**{"decider.python": "python3"})).python) == Path("/opt/py/bin/python3")
    assert LayaProcess(make_cfg(**{"decider.python": "no-such-python"})).python == "no-such-python"  # left to the OS


def test_the_body_service_finds_edgewatch_after_moving_into_pi(tmp_path, fake_pi, monkeypatch):
    """service.py builds the pi backend, which chdirs into ~/pi, before it builds the decider."""
    ew = tmp_path / "ew"
    (ew / "iro-autonomy").mkdir(parents=True)
    monkeypatch.chdir(ew / "iro-autonomy")
    cfg = config.load(None, ['backend.kind="pi"', f'backend.pi_dir="{fake_pi.as_posix()}"', 'decider.enabled=true',
                             'decider.edgewatch_dir=".."', 'decider.log=""', 'speech.enabled=false'])
    svc = Service(cfg)
    assert os.path.samefile(os.getcwd(), fake_pi)  # the backend moved into ~/pi ...
    laya = svc.decider.laya
    assert os.path.samefile(laya.cwd, ew)  # ... and the decider still uses the edgewatch iro was started next to
    assert Path(laya.model_dir) == Path(laya.cwd) / "models" / "laya" / "en"


def test_the_service_anchors_a_config_it_is_handed(tmp_path, fake_pi, monkeypatch):
    """A config built in code (make_cfg, not config.load) gets the same treatment before the chdir."""
    ew = tmp_path / "ew"
    (ew / "iro-autonomy").mkdir(parents=True)
    monkeypatch.chdir(ew / "iro-autonomy")
    cfg = make_cfg(**{"backend.kind": "pi", "backend.pi_dir": str(fake_pi), "decider.enabled": True,
                      "decider.edgewatch_dir": "..", "decider.log": "logs/d.jsonl", "speech.enabled": False})
    svc = Service(cfg)
    assert os.path.samefile(svc.decider.laya.cwd, ew)
    assert svc.decider.log_path.is_absolute() and svc.decider.log_path.name == "d.jsonl"
    assert os.path.samefile(svc.decider.log_path.parent.parent, ew / "iro-autonomy")  # not under ~/pi
