#!/usr/bin/env bash
# Checks and helpers for install_pi.sh. Sourced, never run: it only defines functions, and they are safe under
# `set -u` and `set -e`. The first four checks run before the installer changes anything; the others run in its
# steps. Bash builtins, plus realpath (coreutils) and, in Git Bash on Windows, cygpath.
#
#   iro_env_check <iro.env>                  0 ok; 2 an old laptop profile; 3 some other value
#   effective_profile <iro.env> <requested>  prints the IRO profile to install and start (4 on a conflict)
#   model_check <edgewatch dir> <fer|deepface>   1 when a face model is missing, empty or a Git LFS pointer
#   protected_path_check <label> <path>      1 when the path is ~/pi, ~/pi2, ~/robot-venv, ~/esptool-venv or inside one
#   laya_check <edgewatch dir>               1 when one of Laya's four files is missing, empty or a Git LFS pointer
#   make_venv <dir> [--system-site-packages] python3 -m venv; on failure it says what to install and returns 1
#   normalize_path <path>                    prints the path absolute and clean (~ expanded); 1 when it is relative
#   venv_check <dir>                         1 unless <dir>/bin/python really belongs to the venv in <dir>

IRO_PROFILE_FER=configs/iro_fer.yaml
IRO_PROFILE_DEEPFACE=configs/iro_deepface.yaml

# The value of the last IRO_EMOTION_CONFIG= line in an env file, as systemd reads it: whitespace around the value
# and one pair of quotes removed, and what is inside the quotes kept exactly. Returns 1 when the file is missing or
# has no such line.
_env_emotion_config() {
  local f="$1" line v found=1
  [ -f "$f" ] || return 1
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"                 # leading whitespace
    case "$line" in IRO_EMOTION_CONFIG=*) ;; *) continue ;; esac
    v="${line#IRO_EMOTION_CONFIG=}"
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%"${v##*[![:space:]]}"}"                          # trailing whitespace
    case "$v" in                                            # quoted: the path systemd will use, spaces and all
      \"*\") v="${v#\"}"; v="${v%\"}" ;;
      \'*\') v="${v#\'}"; v="${v%\'}" ;;
    esac
    _ENV_EMOTION_CONFIG="$v"
    found=0
  done < "$f"
  return "$found"
}

iro_env_check() {
  local _ENV_EMOTION_CONFIG=""
  _env_emotion_config "${1-}" || return 0
  case "$_ENV_EMOTION_CONFIG" in
    "$IRO_PROFILE_FER"|"$IRO_PROFILE_DEEPFACE") return 0 ;;
    configs/emotion_fer.yaml)
      echo "   error: $1 names $_ENV_EMOTION_CONFIG, a laptop profile that IRO's eyes no longer use."
      echo "   Replace that line with:  IRO_EMOTION_CONFIG=$IRO_PROFILE_FER"
      return 2 ;;
    configs/emotion.yaml)
      echo "   error: $1 names $_ENV_EMOTION_CONFIG, a laptop profile that IRO's eyes no longer use."
      echo "   Replace that line with:  IRO_EMOTION_CONFIG=$IRO_PROFILE_DEEPFACE"
      return 2 ;;
    *)
      echo "   error: $1 names IRO_EMOTION_CONFIG=$_ENV_EMOTION_CONFIG; it must name $IRO_PROFILE_FER or $IRO_PROFILE_DEEPFACE."
      return 3 ;;
  esac
}

effective_profile() {
  local _ENV_EMOTION_CONFIG="" requested="${2-}" wanted
  case "$requested" in
    ""|fer) wanted="$IRO_PROFILE_FER" ;;
    deepface) wanted="$IRO_PROFILE_DEEPFACE" ;;
    *) echo "   error: IRO_EMOTION must be fer or deepface (it is $requested)"; return 4 ;;
  esac
  if _env_emotion_config "${1-}"; then
    case "$_ENV_EMOTION_CONFIG" in
      "$IRO_PROFILE_FER"|"$IRO_PROFILE_DEEPFACE")
        if [ -n "$requested" ] && [ "$_ENV_EMOTION_CONFIG" != "$wanted" ]; then
          echo "   error: $1 names IRO_EMOTION_CONFIG=$_ENV_EMOTION_CONFIG but IRO_EMOTION=$requested asks for $wanted."
          echo "   Unset IRO_EMOTION to keep $_ENV_EMOTION_CONFIG, or change that line in $1."
          return 4
        fi
        echo "$_ENV_EMOTION_CONFIG"
        return 0 ;;
    esac
  fi
  echo "$wanted"
}

# One model file: prints an error or warning line when it is missing, empty or a Git LFS pointer. $1 file, $2 the
# label it is shown by, $3 error or warning. Returns 1 when it is bad.
_model_file_ok() {
  local f="$1" shown="$2" level="$3" first=""
  if [ ! -f "$f" ]; then
    echo "   $level: $shown is missing"
    return 1
  fi
  if [ ! -s "$f" ]; then
    echo "   $level: $shown is empty"
    return 1
  fi
  { IFS= read -r first || true; } < "$f" 2>/dev/null
  case "$first" in
    "version https://git-lfs"*)
      echo "   $level: $shown is a Git LFS pointer, not the model (copy the real file from the laptop)"
      return 1 ;;
  esac
  return 0
}

model_check() {
  local ew="${1-}" emotion="${2-}" bad=0 cls
  case "$emotion" in
    deepface) cls=models/emotion/facial_expression_model_weights.onnx ;;
    *) cls=models/emotion/ferplus_pd.onnx ;;
  esac
  _model_file_ok "$ew/models/emotion/face_detection_yunet_2023mar.onnx" "models/emotion/face_detection_yunet_2023mar.onnx" error || bad=1
  _model_file_ok "$ew/$cls" "$cls" error || bad=1
  _model_file_ok "$ew/models/yolo/yolov8n_320.onnx" "models/yolo/yolov8n_320.onnx" warning \
    || true
  return "$bad"
}

# A configured path as the body service reads it (config.absolute): a leading ~ is expanded. Prints the path, and
# returns 1 when it is still not absolute, since the body would anchor it wherever the unit starts.
_expand_path() {
  local p="${1-}"
  case "$p" in "~"|"~/"*) p="$HOME${p#"~"}" ;; esac
  case "$p" in
    /*|[A-Za-z]:/*) echo "$p" ;;     # absolute (a drive letter: Git Bash on Windows)
    *) return 1 ;;
  esac
}

# The path as one absolute, clean text: ~ expanded, ./ and ../ removed, links followed. Used for what the installer
# creates and renders, after protected_path_check passed it.
normalize_path() {
  local p
  p="$(_expand_path "${1-}")" || return 1
  realpath -m -- "$p"
}

# The setup the user keeps untouched. A path is compared by folder after ~ is expanded and realpath -m removes ./ and
# ../ and follows links (also for the protected folders themselves, in case ~/pi is a link), so ~/pi_prithiveen,
# ~/pi2x and ~/robot-venv2 pass and ~/pi, ~/pi/ and ~/pi/x do not. A relative path is refused.
protected_path_check() {
  local label="${1-}" given="${2-}" p h d prot
  p="$(_expand_path "$given")" || {
    echo "   error: $label is $given, which is not an absolute path (write it as /home/... or ~/...)"
    return 1
  }
  h="$HOME"
  if command -v cygpath >/dev/null 2>&1; then p="$(cygpath -u -- "$p")"; h="$(cygpath -u -- "$h")"; fi   # Git Bash only
  p="$(realpath -m -- "$p")" || return 1
  h="$(realpath -m -- "$h")" || return 1
  for d in pi pi2 robot-venv esptool-venv; do
    for prot in "$h/$d" "$(realpath -m -- "$h/$d")"; do
      case "$p" in
        "$prot"|"$prot/"*)
          echo "   error: $label is $given, which is inside the setup the user keeps untouched (~/pi, ~/pi2, ~/robot-venv, ~/esptool-venv)"
          return 1 ;;
      esac
    done
  done
  return 0
}

# Laya's four files in <edgewatch>/models/laya/en: one line per bad file. Returns 1 when any is bad.
laya_check() {
  local dir="${1-}/models/laya/en" bad=0 name f first
  for name in model_int8.onnx tokenizer.json tokenizer_config.json rl_agent_config.json; do
    f="$dir/$name"
    if [ ! -f "$f" ]; then
      echo "   missing: $f"; bad=1; continue
    fi
    if [ ! -s "$f" ]; then
      echo "   empty: $f"; bad=1; continue
    fi
    first=""
    { IFS= read -r first || true; } < "$f" 2>/dev/null
    case "$first" in
      "version https://git-lfs"*) echo "   Git LFS pointer, not the file: $f"; bad=1 ;;
    esac
  done
  return "$bad"
}

# A venv without sudo: when python3 cannot make one, say what to install and let the user run it.
make_venv() {
  local dir="${1-}"
  shift
  python3 -m venv "$@" "$dir" || {
    echo "   python3 -m venv failed: install python3-venv yourself (sudo apt install python3-venv), then run this again"
    return 1
  }
}

# A venv copied from another one (cp -a) keeps scripts that name the old venv's python: pip run through them would
# install into the old venv. So the installer runs `bin/python -m pip`, and first checks that this python's
# sys.prefix is the venv itself.
venv_check() {
  local dir="${1-}" prefix
  prefix="$("$dir/bin/python" -c 'import sys; print(sys.prefix)')" || prefix=""
  if [ -z "$prefix" ] || [ "$(realpath -m -- "$prefix")" != "$(realpath -m -- "$dir")" ]; then
    echo "   error: $dir/bin/python belongs to ${prefix:-no venv}, not to $dir: remove $dir and run this again"
    return 1
  fi
}
