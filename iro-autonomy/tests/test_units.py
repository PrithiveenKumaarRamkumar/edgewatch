import shlex
from pathlib import Path

import pytest

from iro import config, laya_bench

HERE = Path(__file__).resolve().parents[1]


def exec_start(unit: str, folder: Path = HERE / "systemd", fill: dict | None = None) -> list[str]:
    """The unit's ExecStart words. fill: @NAME@ -> text, as install_pi.sh renders them (an empty one leaves no word)."""
    text = (folder / unit).read_text(encoding="utf-8").replace("\\\n", " ")
    for name, value in (fill or {}).items():
        text = text.replace(f"@{name}@", value)
    line = next(x for x in text.splitlines() if x.startswith("ExecStart="))
    return shlex.split(line[len("ExecStart="):])


def test_the_eyes_unit_leaves_every_setting_to_the_iro_profile():
    args = exec_start("iro-perception.service")
    assert "--set" not in args
    assert args[args.index("--config") + 1] == "${IRO_EMOTION_CONFIG}" and args[-2:] == ["--source", "${IRO_CAMERA}"]


def test_the_body_unit_points_the_decider_at_the_installers_edgewatch():
    args = exec_start("iro-body.service")
    key, _, raw = args[args.index("--set") + 1].partition("=")
    assert (key, raw) == ("decider.edgewatch_dir", '"@EDGEWATCH@"')
    assert config.parse_value(raw.replace("@EDGEWATCH@", "/home/irorobo/edgewatch")) == "/home/irorobo/edgewatch"


def test_laya_bench_runs_the_iro_profiles():
    assert laya_bench.EMOTION_CONFIGS == {"deepface": "configs/iro_deepface.yaml", "fer": "configs/iro_fer.yaml"}
    ew = HERE.parent
    if not (ew / "configs" / "emotion.yaml").is_file():
        pytest.skip("not inside an edgewatch checkout")
    assert all((ew / c).is_file() for c in laya_bench.EMOTION_CONFIGS.values())


def test_exec_start_joins_wrapped_lines(tmp_path):
    (tmp_path / "x.service").write_text("[Service]\nExecStart=/bin/a -m b \\\n    --set k=v \\\n    run\n", encoding="utf-8", newline="\n")
    assert exec_start("x.service", tmp_path) == ["/bin/a", "-m", "b", "--set", "k=v", "run"]


def sets(args: list[str]) -> dict[str, str]:
    return dict(a.partition("=")[::2] for i, a in enumerate(args) if i and args[i - 1] == "--set")


@pytest.mark.parametrize("mics", [False, True])
@pytest.mark.parametrize("agent", [False, True])
def test_body_unit_renders(mics, agent):
    pi = "/home/irorobo/pi_prithiveen"
    fill = {"IRO_HOME": f"{pi}/edgewatch/iro-autonomy", "EDGEWATCH": f"{pi}/edgewatch", "ROBOT_PYTHON": f"{pi}/.venv/bin/python",
            "PI_DIR": pi, "IRO_SET": "--set speech.enabled=true" if mics else "", "BODY_FLAGS": "" if agent else "--no-agent"}
    args = exec_start("iro-body.service", fill=fill)
    assert args[:3] == [f"{pi}/.venv/bin/python", "-m", "iro"] and "@" not in " ".join(args)
    found = sets(args)
    assert config.parse_value(found["backend.pi_dir"]) == pi
    assert config.parse_value(found["decider.edgewatch_dir"]) == f"{pi}/edgewatch"
    assert ("speech.enabled" in found) is mics and (not mics or found["speech.enabled"] == "true")
    assert args.count("body") == 1
    assert args[args.index("body") + 1:] == ([] if agent else ["--no-agent"])


def test_iro_toml_safe_defaults():
    cfg = config.load(HERE / "configs" / "iro.toml")
    assert cfg["speech"]["enabled"] is False
    assert cfg["sound_direction"]["enabled"] is False
    assert cfg["arbiter"]["allow_agent_drive"] is False
    assert cfg["control"]["host"] == "127.0.0.1"
    assert (HERE / "configs" / "iro.toml").read_text(encoding="utf-8").count('pi_dir = "~/pi_prithiveen"') == 1
    assert cfg["backend"]["pi_dir"] == str(Path("~/pi_prithiveen").expanduser())   # config.load() makes it absolute
    assert cfg["decider"]["edgewatch_dir"] == str(Path("~/pi_prithiveen/edgewatch").expanduser())
    assert config.DEFAULTS["backend"]["pi_dir"] == "~/pi_prithiveen" and config.DEFAULTS["speech"]["enabled"] is False
    assert config.DEFAULTS["decider"]["edgewatch_dir"] == "~/pi_prithiveen/edgewatch"   # no --config: the same
