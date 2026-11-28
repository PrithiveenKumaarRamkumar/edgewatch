import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
INSTALL, CHECKS = SCRIPTS / "install_pi.sh", SCRIPTS / "install_checks.sh"
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 12902400\n"


def find_bash():
    if sys.platform == "win32" and shutil.which("git"):  # Git for Windows' bash; System32's bash.exe is WSL
        exe = Path(shutil.which("git")).resolve().parents[1] / "bin" / "bash.exe"
        if exe.is_file():
            return str(exe)
    return shutil.which("bash")


BASH = find_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")


def run_check(fn, *args):
    return subprocess.run([BASH, "-c", f'source "{CHECKS.as_posix()}"; {fn} "$@"', "check", *args],
                          capture_output=True, text=True)


def test_the_installer_parses_and_installs_what_was_measured():
    for f in (INSTALL, CHECKS):
        assert subprocess.run([BASH, "-n", f.as_posix()]).returncode == 0, f.name
    text = INSTALL.read_text(encoding="utf-8")
    for needed in ("opencv-python-headless==5.0.0.93", "onnxruntime==1.31.1", "numpy==2.5.4",
                   "configs/iro_fer.yaml", "configs/iro_deepface.yaml", "iro_env_check", "model_check"):
        assert needed in text, needed
    assert "mediapipe" not in text and "python3-opencv" not in text and "detector=yunet" not in text


@pytest.mark.parametrize("content,code,expect", [
    (None, 0, ""),
    ("IRO_CAMERA=0\n", 0, ""),
    ("IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n", 0, ""),
    ("IRO_EMOTION_CONFIG=configs/emotion_fer.yaml\n", 2, "IRO_EMOTION_CONFIG=configs/iro_fer.yaml"),
    ('IRO_EMOTION_CONFIG="configs/emotion.yaml"\n', 2, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml"),
    ("IRO_EMOTION_CONFIG=configs/mine.yaml\n", 3, "configs/iro_fer.yaml"),
    ('IRO_EMOTION_CONFIG="configs/iro_fer.yaml "\n', 3, "IRO_EMOTION_CONFIG=configs/iro_fer.yaml ;"),  # systemd keeps it
    ("IRO_EMOTION_CONFIG=configs/iro_fer.yaml  \n", 0, ""),                    # unquoted: systemd trims the spaces
])
def test_an_old_iro_env_must_name_an_iro_profile(tmp_path, content, code, expect):
    env = tmp_path / "iro.env"
    if content is not None:
        env.write_text(content, newline="\n")
    r = run_check("iro_env_check", env.as_posix())
    assert r.returncode == code and expect in r.stdout


YUNET, FER, DEEP, PERSON = ("models/emotion/face_detection_yunet_2023mar.onnx", "models/emotion/ferplus_pd.onnx",
                            "models/emotion/facial_expression_model_weights.onnx", "models/yolo/yolov8n_320.onnx")


def edgewatch_tree(tmp_path, files: dict) -> Path:
    """An edgewatch tree holding `files`: path -> "real" (4 KB of bytes), "pointer" (a Git LFS pointer) or "empty"."""
    ew = tmp_path / "edgewatch"
    for rel, kind in files.items():
        p = ew / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if kind == "pointer":
            p.write_text(LFS_POINTER, newline="\n")
        elif kind == "empty":
            p.write_bytes(b"")
        else:
            p.write_bytes(os.urandom(4096))
    return ew


@pytest.mark.parametrize("emotion,files,code,expect", [
    ("fer", {FER: "real", PERSON: "real"}, 1, ["error", "face_detection_yunet_2023mar.onnx", "missing"]),
    ("fer", {YUNET: "real", FER: "pointer", PERSON: "real"}, 1, ["error", "ferplus_pd.onnx", "Git LFS pointer"]),
    ("fer", {YUNET: "empty", FER: "real", PERSON: "real"}, 1, ["error: models/emotion/face_detection_yunet_2023mar.onnx is empty"]),
    ("fer", {YUNET: "real", FER: "real", PERSON: "empty"}, 0, ["warning: models/yolo/yolov8n_320.onnx is empty"]),
    ("deepface", {YUNET: "real", FER: "real", PERSON: "real"}, 1, ["facial_expression_model_weights.onnx", "missing"]),
    ("fer", {YUNET: "real", FER: "real", PERSON: "pointer"}, 0, ["warning", "yolov8n_320.onnx"]),
    ("deepface", {YUNET: "real", DEEP: "real", PERSON: "real"}, 0, []),
])
def test_model_check_stops_on_a_bad_face_model_and_warns_on_a_bad_person_model(tmp_path, emotion, files, code, expect):
    r = run_check("model_check", edgewatch_tree(tmp_path, files).as_posix(), emotion)
    assert r.returncode == code and all(x in r.stdout for x in expect)
    if not expect:
        assert r.stdout.strip() == ""


@pytest.mark.parametrize("content,requested,code,profile", [
    (None, "", 0, "configs/iro_fer.yaml"),
    (None, "deepface", 0, "configs/iro_deepface.yaml"),
    ("IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", "", 0, "configs/iro_deepface.yaml"),   # a rerun keeps deepface
    ("IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n", "fer", 0, "configs/iro_fer.yaml"),
    ("IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", "fer", 4, ""),
])
def test_the_profile_is_the_one_iro_env_names_unless_it_names_none(tmp_path, content, requested, code, profile):
    env = tmp_path / "iro.env"
    if content is not None:
        env.write_text(content, newline="\n")
    r = run_check("effective_profile", env.as_posix(), requested)
    assert r.returncode == code
    if code == 0:
        assert r.stdout.strip() == profile
    else:
        assert "configs/iro_deepface.yaml" in r.stdout and "IRO_EMOTION=fer" in r.stdout


# What the installer would install into, and the folder name each gets under tmp_path/absent
INSTALL_PATHS = {"ROBOT_VENV": "robot-venv", "EDGEWATCH": "edgewatch", "PI_DIR": "pi", "IRO_WORKSPACE": "workspace",
                 "IRO_MODEL": "model"}
TRAPPED = ("sudo", "apt", "apt-get", "python3", "systemctl", "ollama", "zeroclaw")   # system commands it may call


def stand_in(path: Path, script: str = 'echo "   stand-in: $*"') -> None:
    """An executable script standing in for a program; by default it prints its arguments."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{script}\n", newline="\n")
    path.chmod(0o755)


def run_installer(tmp_path, env_line, emotion=None, **stand_ins):
    """install_pi.sh in a throwaway HOME. ROBOT_VENV, EDGEWATCH, PI_DIR, IRO_WORKSPACE and IRO_MODEL name folders under
    tmp_path that don't exist, whatever the caller exported, and the system commands it may call are trapped, so no
    run can reach a real install. IRO_EMOTION is `emotion`, or unset. stand_ins: folders a test built under tmp_path."""
    home = tmp_path / "home"
    (home / ".config" / "iro").mkdir(parents=True)
    (home / ".config" / "iro" / "iro.env").write_text(env_line, newline="\n")
    trapped = tmp_path / "trapped.log"
    for name in TRAPPED:
        stand_in(tmp_path / "trap" / name, f'echo "{name} $*" >> "{trapped.as_posix()}"\nexit 1')
    env = {k: v for k, v in os.environ.items() if k != "IRO_EMOTION"}
    env.update({k: (tmp_path / "absent" / name).as_posix() for k, name in INSTALL_PATHS.items()})
    for k, path in stand_ins.items():
        assert k in INSTALL_PATHS and Path(path).is_relative_to(tmp_path)
        env[k] = Path(path).as_posix()
    if emotion is not None:
        env["IRO_EMOTION"] = emotion
    env["HOME"] = home.as_posix()                       # the installer only ever sees this throwaway home
    env["PATH"] = str(tmp_path / "trap") + os.pathsep + env["PATH"]
    env.setdefault("USER", "iro")                       # its group check names $USER, under set -u
    r = subprocess.run([BASH, INSTALL.as_posix()], capture_output=True, text=True, env=env)
    assert not (tmp_path / "absent").exists()
    assert not trapped.exists(), f"the installer called {trapped.read_text()}"
    return r


def stand_in_robot(tmp_path, profile=True, verify="") -> dict:
    """A robot venv and an edgewatch checkout of stand-ins, so the installer can reach step 3 and install nothing.
    Their python and pip only print what they were asked; `verify` runs for `emotion verify`."""
    venv, ew = tmp_path / "robot-venv", edgewatch_tree(tmp_path, {YUNET: "real", FER: "real", PERSON: "real"})
    for exe in (venv / "bin" / "python", venv / "bin" / "pip", ew / ".venv" / "bin" / "pip"):
        stand_in(exe)
    stand_in(ew / ".venv" / "bin" / "python",
             f'echo "   stand-in: $*"\ncase "$*" in *"emotion verify"*) {verify or ":"} ;; esac')
    if profile:
        (ew / "configs").mkdir()
        (ew / "configs" / "iro_fer.yaml").write_text("base: iro_deepface.yaml\n", newline="\n")
    return {"ROBOT_VENV": venv, "EDGEWATCH": ew}


def test_a_rejected_iro_env_stops_the_installer_before_it_changes_anything(tmp_path):
    line = "IRO_EMOTION_CONFIG=configs/emotion_fer.yaml\n"
    r = run_installer(tmp_path, line)
    assert r.returncode == 1 and "IRO_EMOTION_CONFIG=configs/iro_fer.yaml" in r.stdout
    assert "== 1/7" not in r.stdout                     # it stopped before its first step
    home = tmp_path / "home"
    assert {p.relative_to(home).as_posix() for p in home.rglob("*")} == {".config", ".config/iro", ".config/iro/iro.env"}
    assert (home / ".config" / "iro" / "iro.env").read_bytes() == line.encode()


def test_a_conflicting_iro_emotion_stops_the_installer_before_its_first_step(tmp_path):
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", emotion="fer")
    assert r.returncode == 1 and "IRO_EMOTION=fer" in r.stdout and "== 1/7" not in r.stdout


def test_a_valid_iro_env_lets_the_installer_reach_its_checks(tmp_path):
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n")
    assert "== 1/7" in r.stdout and "robot-venv" in r.stdout and r.returncode == 1   # ROBOT_VENV names no folder
    assert "== 2/7" not in r.stdout


def test_the_installer_never_sees_the_callers_install_paths(tmp_path, monkeypatch):
    for k in INSTALL_PATHS:                             # as a shell on IRO might export them
        monkeypatch.setenv(k, (tmp_path / "exported" / k.lower()).as_posix())
    monkeypatch.setenv("IRO_EMOTION", "deepface")       # it would conflict with this iro.env
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n")
    assert "== 1/7" in r.stdout and "exported" not in r.stdout
    assert f"no {(tmp_path / 'absent' / 'robot-venv').as_posix()}:" in r.stdout


def test_a_missing_profile_stops_the_installer_with_a_message(tmp_path):
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", **stand_in_robot(tmp_path, profile=False))
    assert r.returncode == 1 and "== 3/7" in r.stdout and "emotion install" not in r.stdout
    assert "has no configs/iro_fer.yaml: check out iro-companion there, then run this again" in r.stdout


def test_a_failed_emotion_verify_says_what_to_do(tmp_path):
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", **stand_in_robot(tmp_path, verify="exit 1"))
    assert r.returncode == 1 and "emotion verify" in r.stdout and "== 4/7" not in r.stdout
    assert "   copy the models from the laptop (models/ comes through Git LFS), then run this again" in r.stdout


def test_the_closing_help_runs_the_doctor_on_the_edgewatch_it_installed():
    help_text = re.search(r"^cat <<EOF\n.*?^EOF$", INSTALL.read_text(encoding="utf-8"), re.S | re.M).group(0)
    env = {**os.environ, "ROBOT_VENV": "/home/iro/robot-venv", "EDGEWATCH": "/home/iro/edgewatch", "USER": "iro"}
    r = subprocess.run([BASH, "-c", help_text], capture_output=True, text=True, env=env)
    assert ("3. Check:   /home/iro/robot-venv/bin/python -m iro --set 'decider.edgewatch_dir=\"/home/iro/edgewatch\"' "
            "doctor") in r.stdout
