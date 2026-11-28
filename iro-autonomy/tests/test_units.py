import shlex
from pathlib import Path

import pytest

from iro import config, laya_bench

HERE = Path(__file__).resolve().parents[1]


def exec_start(unit: str, folder: Path = HERE / "systemd") -> list[str]:
    text = (folder / unit).read_text(encoding="utf-8").replace("\\\n", " ")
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
