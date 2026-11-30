import os
import re
import shlex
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


def run_installer(tmp_path, env_line, emotion=None, allow=(), succeed=(), files=None, exes=None, extra_env=None, **stand_ins):
    """install_pi.sh in a throwaway HOME. ROBOT_VENV, EDGEWATCH, PI_DIR, IRO_WORKSPACE and IRO_MODEL name folders under
    tmp_path that don't exist, whatever the caller exported, and the system commands it may call are trapped, so no
    run can reach a real install. IRO_EMOTION is `emotion`, or unset.
    allow: trapped commands this run may call (they fail); succeed: ones it may call and that succeed; files: paths
    under the home to create, with their text; exes: the same, as stand-in programs. extra_env: more variables, such as IRO_AGENT=1.
    stand_ins: folders a test built under tmp_path."""
    home = tmp_path / "home"
    (home / ".config" / "iro").mkdir(parents=True)
    (home / ".config" / "iro" / "iro.env").write_text(env_line, newline="\n")
    trapped = tmp_path / "trapped.log"
    for name in TRAPPED:
        stand_in(tmp_path / "trap" / name, f'echo "{name} $*" >> "{trapped.as_posix()}"\nexit {0 if name in succeed else 1}')
    for rel, text in (files or {}).items():
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        (home / rel).write_text(text, newline="\n")
    for rel, script in (exes or {}).items():
        stand_in(home / rel, script)
    env = {k: v for k, v in os.environ.items() if k != "IRO_EMOTION"}
    env.update({k: (tmp_path / "absent" / name).as_posix() for k, name in INSTALL_PATHS.items()})
    for k, path in stand_ins.items():
        assert k in INSTALL_PATHS and Path(path).is_relative_to(tmp_path)
        env[k] = Path(path).as_posix()
    if emotion is not None:
        env["IRO_EMOTION"] = emotion
    env.update(extra_env or {})
    env["HOME"] = home.as_posix()                       # the installer only ever sees this throwaway home
    env["PATH"] = str(tmp_path / "trap") + os.pathsep + env["PATH"]
    env.setdefault("USER", "iro")                       # its group check names $USER, under set -u
    r = subprocess.run([BASH, INSTALL.as_posix()], capture_output=True, text=True, env=env)
    assert not (tmp_path / "absent").exists()
    if trapped.exists():
        called = {line.split()[0] for line in trapped.read_text().splitlines()}
        assert called <= set(allow) | set(succeed), f"the installer called {trapped.read_text()}"
    return r


def venv_python(path: Path, script: str = ":", prefix=None) -> None:
    """A venv's python as a stand-in: it answers the sys.prefix question with `prefix` (default: the venv's folder),
    and otherwise prints its arguments and runs `script`."""
    prefix = prefix or path.parents[1]
    stand_in(path, f'case "$*" in *sys.prefix*) echo "{Path(prefix).as_posix()}"; exit 0 ;; esac\n'
                   f'echo "   stand-in: $*"\n{script}')


def stand_in_robot(tmp_path, profile=True, verify="", robot_prefix=None) -> dict:
    """A robot venv and an edgewatch checkout of stand-ins, so the installer can reach step 3 and install nothing.
    Their python and pip only print what they were asked; `verify` runs for `emotion verify`."""
    venv, ew = tmp_path / "robot-venv", edgewatch_tree(tmp_path, {YUNET: "real", FER: "real", PERSON: "real"})
    venv_python(venv / "bin" / "python", prefix=robot_prefix)
    for exe in (venv / "bin" / "pip", ew / ".venv" / "bin" / "pip"):
        stand_in(exe)
    venv_python(ew / ".venv" / "bin" / "python", f'case "$*" in *"emotion verify"*) {verify or ":"} ;; esac')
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


def test_a_valid_iro_env_lets_the_installer_reach_its_steps(tmp_path):
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_deepface.yaml\n", allow=("python3",))
    assert "== 1/7" in r.stdout and "== 2/7" in r.stdout and "== 3/7" not in r.stdout
    assert r.returncode == 1 and "python3 -m venv failed: install python3-venv yourself" in r.stdout


def test_the_installer_never_sees_the_callers_install_paths(tmp_path, monkeypatch):
    for k in INSTALL_PATHS:                             # as a shell on IRO might export them
        monkeypatch.setenv(k, (tmp_path / "exported" / k.lower()).as_posix())
    monkeypatch.setenv("IRO_EMOTION", "deepface")       # it would conflict with this iro.env
    r = run_installer(tmp_path, "IRO_EMOTION_CONFIG=configs/iro_fer.yaml\n", allow=("python3",))
    assert "== 1/7" in r.stdout and "exported" not in r.stdout
    assert f"2/7 iro into {(tmp_path / 'absent' / 'robot-venv').as_posix()}" in r.stdout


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
    env = {**os.environ, "ROBOT_VENV": "/home/iro/robot-venv", "EDGEWATCH": "/home/iro/edgewatch", "USER": "iro",
           "PI_DIR": "/home/iro/pi_prithiveen", "IRO_AGENT": "", "IRO_MICS": ""}
    r = subprocess.run([BASH, "-c", help_text], capture_output=True, text=True, env=env)
    assert ("Check:   /home/iro/robot-venv/bin/python -m iro --set 'decider.edgewatch_dir=\"/home/iro/edgewatch\"' "
            "--set 'backend.pi_dir=\"/home/iro/pi_prithiveen\"' doctor") in r.stdout


def home_check(home, fn, *args):
    return subprocess.run([BASH, "-c", f'source "{CHECKS.as_posix()}"; {fn} "$@"', "check", *args],
                          capture_output=True, text=True, env={**os.environ, "HOME": home})


@pytest.mark.parametrize("path,code", [
    ("/home/u/pi", 1), ("/home/u/pi/", 1), ("/home/u/pi/x", 1), ("/home/u/./pi", 1), ("/home/u/pi2/x", 1),
    ("/home/u/robot-venv", 1), ("/home/u/esptool-venv/bin", 1), ("/home/u/x/../pi/y", 1),
    ("/home/u/pi_prithiveen", 0), ("/home/u/pi_prithiveen/.venv", 0), ("/home/u/pi2x", 0),
    ("/home/u/robot-venv2", 0), ("/home/u/pi_prithiveen/edgewatch", 0),
    ("~/pi", 1), ("~/pi/x", 1), ("~/robot-venv", 1), ("~/esptool-venv/bin", 1), ("~/pi2", 1), ("~", 0),
    ("~/pi_prithiveen", 0), ("~/pi2x", 0),
    ("pi", 2), ("./pi", 2), ("pi_prithiveen", 2), ("../pi", 2), ("", 2),
])
def test_protected_path_check(path, code):
    r = home_check("/home/u", "protected_path_check", "PI_DIR", path)
    assert r.returncode == (1 if code else 0)
    if code == 2:    # relative: the body would anchor it wherever the unit starts
        assert r.stdout.strip() == f"error: PI_DIR is {path}, which is not an absolute path (write it as /home/... or ~/...)"
    elif code:
        assert r.stdout.strip() == (f"error: PI_DIR is {path}, which is inside the setup the user keeps untouched "
                                    "(~/pi, ~/pi2, ~/robot-venv, ~/esptool-venv)")
    else:
        assert r.stdout == ""


LAYA = ("model_int8.onnx", "tokenizer.json", "tokenizer_config.json", "rl_agent_config.json")


def laya_tree(tmp_path, bad=None):
    """An edgewatch folder with Laya's four files; `bad` is (file name, "missing" | "empty" | "pointer")."""
    ew = tmp_path / "ew"
    d = ew / "models" / "laya" / "en"
    d.mkdir(parents=True)
    for name in LAYA:
        kind = bad[1] if bad and bad[0] == name else "real"
        if kind != "missing":
            (d / name).write_bytes(b"" if kind == "empty" else LFS_POINTER.encode() if kind == "pointer" else os.urandom(4096))
    return ew


@pytest.mark.parametrize("bad,label", [
    (None, ""),
    (("model_int8.onnx", "missing"), "missing:"),
    (("tokenizer.json", "empty"), "empty:"),
    (("model_int8.onnx", "pointer"), "Git LFS pointer, not the file:"),
])
def test_laya_check(tmp_path, bad, label):
    ew = laya_tree(tmp_path, bad)
    r = run_check("laya_check", ew.as_posix())
    if bad:
        assert r.returncode == 1
        assert r.stdout.strip() == f"{label} {ew.as_posix()}/models/laya/en/{bad[0]}"
    else:
        assert r.returncode == 0 and r.stdout == ""


def test_make_venv_no_sudo(tmp_path):
    trapped = tmp_path / "trapped.log"
    for name in TRAPPED:
        stand_in(tmp_path / "trap" / name, f'echo "{name} $*" >> "{trapped.as_posix()}"\nexit 1')
    env = {**os.environ, "PATH": str(tmp_path / "trap") + os.pathsep + os.environ["PATH"]}
    venv = (tmp_path / "v").as_posix()
    r = subprocess.run([BASH, "-c", f'source "{CHECKS.as_posix()}"; make_venv "$1" --system-site-packages', "x", venv],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 1
    assert r.stdout.strip() == ("python3 -m venv failed: install python3-venv yourself (sudo apt install python3-venv), "
                                "then run this again")
    assert trapped.read_text().strip() == f"python3 -m venv --system-site-packages {venv}"   # nothing else ran


def sudo_problem(line: str, in_heredoc: bool = False):
    """Why this script line may run sudo, or None. sudo may only be printed: on an echo, printf, warn or say line (never
    after ; & | or inside $( ) or backticks), in a comment, or in a heredoc body that runs nothing."""
    if "sudo" not in line or line.lstrip().startswith("#"):
        return None
    if in_heredoc:
        return "command substitution in a heredoc body" if "$(" in line or "`" in line else None
    if not re.match(r"\s*(echo|printf|warn|say)\s", line):
        return "sudo on a line that is not printing"
    if re.search(r"(\$\(|`)\s*sudo", line):
        return "sudo in a command substitution"
    try:
        words = set(shlex.shlex(line, posix=True, punctuation_chars=True))
    except ValueError:
        return "a line that cannot be read"
    return "another command on a printing line" if words & {";", "&&", "||", "|", "&", "(", ")"} else None


def test_installer_runs_no_sudo():
    seen = 0
    for f in (INSTALL, CHECKS):
        end = None
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            problem = sudo_problem(line, in_heredoc=bool(end))
            assert problem is None, f"{f.name}:{n}: {problem}: {line.strip()}"
            seen += "sudo" in line
            if end:
                end = None if line.strip() == end else end
            else:
                m = re.search(r"(?<![<(])<<-?\s*['\"]?(\w+)", line)
                end = m.group(1) if m else None
    assert seen >= 2                                    # the check does look at the lines it should


@pytest.mark.parametrize("line", [
    'x="$(sudo id)"', '"sudo" apt install x', 'bash -c "sudo id"', 'echo hi; sudo id', 'echo "$(sudo id)"',
    'echo ok && sudo id', 'sudo apt install -y python3-venv', 'echo "a" | sudo tee x',
])
def test_the_sudo_check_catches_a_command(line):
    assert sudo_problem(line) is not None


@pytest.mark.parametrize("line,heredoc", [
    ('echo "   python3 -m venv failed (sudo apt install python3-venv)"', False),
    ('  At boot:    systemctl --user enable $IRO_UNITS && sudo loginctl enable-linger $USER', True),
    ('# never sudo', False), ('x=$((1 << 2))', False),
])
def test_the_sudo_check_allows_printed_text(line, heredoc):
    assert sudo_problem(line, in_heredoc=heredoc) is None


def test_installer_refuses_pi(tmp_path):
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", PI_DIR=tmp_path / "home" / "pi")
    assert r.returncode != 0 and "== 1/7" not in r.stdout
    assert "PI_DIR is " in r.stdout and "inside the setup the user keeps untouched" in r.stdout
    home = tmp_path / "home"
    assert {p.relative_to(home).as_posix() for p in home.rglob("*")} == {".config", ".config/iro", ".config/iro/iro.env"}


@pytest.mark.parametrize("var", ["ROBOT_VENV", "EDGEWATCH"])
def test_installer_refuses_the_other_paths_inside_the_protected_setup(tmp_path, var):
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", **{var: tmp_path / "home" / "robot-venv" / "x"})
    assert r.returncode != 0 and "== 1/7" not in r.stdout and f"{var} is " in r.stdout


def test_agent_steps_are_skipped_without_iro_agent(tmp_path):
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", succeed=("systemctl",), files={".config/iro/webhook_secret": "s\n"},
                      **stand_in_robot(tmp_path))
    assert "5/7 ZeroClaw: skipped" in r.stdout and "6/7 Ollama: skipped" in r.stdout
    home = tmp_path / "home"
    assert not (home / ".config" / "iro" / "zeroclaw").exists()
    units = home / ".config" / "systemd" / "user"
    assert (units / "iro-body.service").is_file() and not (units / "iro-agent.service").exists()
    exec_line = next(x for x in (units / "iro-body.service").read_text().splitlines() if x.startswith("ExecStart="))
    assert exec_line.endswith(" body --no-agent") and "speech.enabled" not in exec_line and "@" not in exec_line


def test_iro_mics_renders_speech_on_into_the_body_unit(tmp_path):
    run_installer(tmp_path, "IRO_CAMERA=0\n", succeed=("systemctl",), files={".config/iro/webhook_secret": "s\n"},
                  extra_env={"IRO_MICS": "1"}, **stand_in_robot(tmp_path))
    unit = tmp_path / "home" / ".config" / "systemd" / "user" / "iro-body.service"
    exec_line = next(x for x in unit.read_text().splitlines() if x.startswith("ExecStart="))
    assert " --set speech.enabled=true body --no-agent" in exec_line


def test_a_symlinked_protected_folder_is_still_protected(tmp_path):
    home, real = tmp_path / "h", tmp_path / "elsewhere"
    real.mkdir(parents=True)
    home.mkdir()
    try:
        os.symlink(real, home / "pi", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot make symlinks here")
    for given in (home / "pi", home / "pi" / "x", real, real / "x"):
        r = home_check(home.as_posix(), "protected_path_check", "PI_DIR", given.as_posix())
        assert r.returncode == 1, given


def test_installer_refuses_a_quoted_tilde_and_a_relative_pi_dir(tmp_path):
    for i, given in enumerate(("~/pi", "pi", "./pi", "~/robot-venv/x")):
        (tmp_path / str(i)).mkdir()
        r = run_installer(tmp_path / str(i), "IRO_CAMERA=0\n", extra_env={"PI_DIR": given})
        assert r.returncode != 0 and "== 1/7" not in r.stdout and f"PI_DIR is {given}," in r.stdout, given
    (tmp_path / "ws").mkdir()
    r = run_installer(tmp_path / "ws", "IRO_CAMERA=0\n",
                      extra_env={"IRO_WORKSPACE": str(tmp_path / "ws" / "home" / "pi" / "ws")})
    assert r.returncode != 0 and "IRO_WORKSPACE is " in r.stdout and "== 1/7" not in r.stdout


def test_a_half_made_venv_is_made_again(tmp_path):
    venv = tmp_path / "half"
    venv_python(venv / "bin" / "python")                # python without pip, as a failed `python3 -m venv` leaves it
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", allow=("python3",), ROBOT_VENV=venv)
    assert "== 2/7" in r.stdout and "python3 -m venv failed" in r.stdout and r.returncode == 1


def test_a_venv_that_is_not_its_own_stops_the_installer(tmp_path):
    other = tmp_path / "home" / "robot-venv"
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", **stand_in_robot(tmp_path, robot_prefix=other))
    assert r.returncode == 1 and "== 3/7" not in r.stdout
    assert f"belongs to {other.as_posix()}, not to {(tmp_path / 'robot-venv').as_posix()}" in r.stdout


def test_the_robot_venv_is_only_read_and_its_packages_go_into_the_new_venv(tmp_path):
    log = tmp_path / "old-python.log"
    script = (f'echo "$*" >> "{log.as_posix()}"\n'
              'case "$*" in *"pip freeze --local --exclude-editable"*) echo "vosk==0.3.45" ;; esac')
    (tmp_path / "tmp").mkdir()
    robot = stand_in_robot(tmp_path)
    new_pip_log = tmp_path / "new-python.log"
    venv_python(robot["ROBOT_VENV"] / "bin" / "python",
                f'echo "$*" >> "{new_pip_log.as_posix()}"\ncase "$*" in *"pip install -r"*) cat "${{5}}" >> "{new_pip_log.as_posix()}" ;; esac')
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", succeed=("systemctl",), files={".config/iro/webhook_secret": "s\n"},
                      exes={"robot-venv/bin/python": script}, extra_env={"TMPDIR": (tmp_path / "tmp").as_posix()}, **robot)
    assert r.returncode == 0, r.stdout
    old = tmp_path / "home" / "robot-venv"
    assert log.read_text().splitlines() == ["-m pip freeze --local --exclude-editable"]   # all it was ever asked
    assert {p.relative_to(old).as_posix() for p in old.rglob("*")} == {"bin", "bin/python"}   # nothing written there
    assert (old / "bin" / "python").read_bytes() == f"#!/bin/sh\n{script}\n".encode()
    lines = new_pip_log.read_text().splitlines()
    install = next(x for x in lines if x.startswith("-m pip install -r "))
    assert "vosk==0.3.45" in lines                      # the new venv's python installed that list
    assert not Path(install.split()[-1]).exists()       # and the temp file is gone
    assert not list((tmp_path / "tmp").iterdir())
    assert any(x.startswith("-m pip install -e ") for x in lines)


def test_the_uninstall_list_names_only_what_the_installer_made(tmp_path):
    (tmp_path / "tmp").mkdir()
    pi = tmp_path / "pi_p"
    robot = stand_in_robot(tmp_path)
    r = run_installer(tmp_path, "IRO_CAMERA=0\n", succeed=("systemctl",), files={".config/iro/webhook_secret": "s\n"},
                      extra_env={"PI_DIR": pi.as_posix()}, **robot)
    tail = r.stdout[r.stdout.index("To remove everything"):]
    assert "systemctl --user stop iro-perception iro-body iro-agent" in tail
    assert "iro-*.service" not in tail
    assert "~/.config/systemd/user/iro-body.service" in tail
    assert "rm -rf ~/.config/iro ~/.local/share/iro" in tail
    # ROBOT_VENV and EDGEWATCH are outside PI_DIR here: they are not offered for deletion
    assert f"# {robot['ROBOT_VENV'].as_posix()} is not inside {pi.as_posix()}" in tail
    assert not re.search(r"^  rm -rf (?!~)", tail, re.M)
