#!/usr/bin/env python3
"""Copy big files from the laptop to IRO over a flaky link: resumable, and checked with sha256.

    python iro-autonomy/scripts/iro_send.py [--host iro] [--retries 40] [--wait 5] LOCAL REMOTE
    python iro-autonomy/scripts/iro_send.py [--host iro] --models EDGEWATCH_ROOT REMOTE_ROOT

The file goes to REMOTE.part with sftp's put, then reput after each drop, until the sizes match. The sha256
is compared on both ends, and only a match is synced to IRO's disk and renamed into place. A mismatch deletes
the .part and fails. Each file prints a line when it starts, and one per retry.

REMOTE is the file's path on IRO: ~/... or relative (both in the home folder), or absolute. These are refused
before anything reaches IRO:
- a path inside ~/pi, ~/pi2, ~/robot-venv or ~/esptool-venv, which nothing may write to;
- a Windows path. Git Bash rewrites ~/x and /home/... into C:/... before Python sees them. In Git Bash, quote a
  ~ path ("~/pi_prithiveen/..."), and put MSYS_NO_PATHCONV=1 before a command with a /home/... path.
- scp's HOST:PATH (iro:~/...), or any ":" in the first folder. Give the path alone, and the host with --host.

A LOCAL file that is a Git LFS pointer is refused too: `git lfs pull` on the laptop brings the real file. --models
checks every model first, so a pointer among them stops it before anything is sent.

Runs on the laptop (Python 3.11+, standard library, OpenSSH's ssh and sftp). Nothing here uses sudo.
"""
from __future__ import annotations

import argparse
import hashlib
import posixpath
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

# The files IRO's profiles need (configs/iro_fer.yaml, configs/iro_deepface.yaml, decision/laya.py). The
# installer's checks require all of them except RetinaFace, the fallback face detector iro_deepface.yaml names.
IRO_MODELS = (
    "models/emotion/face_detection_yunet_2023mar.onnx",
    "models/emotion/retinaface_mv1_0.25.onnx",
    "models/emotion/ferplus_pd.onnx",
    "models/emotion/facial_expression_model_weights.onnx",
    "models/yolo/yolov8n_320.onnx",
    "models/laya/en/model_int8.onnx",
    "models/laya/en/tokenizer.json",
    "models/laya/en/tokenizer_config.json",
    "models/laya/en/rl_agent_config.json",
)

# Folders in IRO's home folder that nothing may write to (spec D8). Whole names: pi_prithiveen passes.
PROTECTED = ("pi", "pi2", "robot-venv", "esptool-venv")

# Never prompt (BatchMode), and end a dead link in about a minute (keepalives) instead of hanging.
SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4")

# A backstop for an ssh call that never ends. It is longer than ssh waits by itself (ConnectTimeout, then the
# keepalives: 20 + 15 x 5 = 95 s), so a dead link normally ends as ssh's own rc 255; either way, ssh() tries again.
# sha256sum and sync of a whole file get more time: IRO's SD card is assumed to read or write at least 2 MB/s.
# sftp gets none, because the keepalives end a dead transfer.
SSH_TIMEOUT = 120.0
DISK_RATE = 2e6

# Errors that another try won't fix, so they stop at once. A name that doesn't resolve is tried again: iro.local
# is mDNS, which a flaky hotspot loses for a while.
LASTING = ("Permission denied (", "Host key verification failed", "Too many authentication failures")

# A REMOTE that Git Bash turned into a Windows path: C:/..., or /c/... when MSYS_NO_PATHCONV=1 meets an unquoted ~.
_WINDOWS_PATH = re.compile(r"[A-Za-z]:|/[A-Za-z](/|$)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
LFS_POINTER = b"version https://git-lfs"   # how a Git LFS pointer file starts


class Stalled(RuntimeError):
    """A command gave no answer within its timeout. ssh() tries it again, as it does an rc 255."""


def real_run(argv, input=None, timeout=None):
    """Runs a command and returns (rc, stdout, stderr). Raises Stalled when it runs past `timeout` seconds."""
    try:
        p = subprocess.run(list(argv), input=input, capture_output=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        raise Stalled(f"{argv[0]} {argv[-2]}: no answer in {timeout:g} s to {argv[-1]!r}; "
                      f"run it again to resume") from None
    return p.returncode, p.stdout, p.stderr


def relative_remote(path: str) -> str:
    """Strip a leading ~ or ~/ : ssh and sftp both start in the home folder, and a quoted ~ is not expanded."""
    if path == "~" or path.startswith("~/"):
        path = path[1:].lstrip("/")
    return path or "."


def remote_path(remote: str) -> str:
    """The path to use on IRO: relative to the home folder (a leading ~/ removed) or absolute, normalised.
    Raises RuntimeError for a Windows path (Git Bash rewrote it), ~user/..., scp's HOST:PATH (a ":" in the first
    folder), a path outside the home folder, one inside ~/pi, ~/pi2, ~/robot-venv or ~/esptool-venv, or a folder."""
    if "\\" in remote or _WINDOWS_PATH.match(remote):
        raise RuntimeError(
            f"REMOTE {remote} is a Windows path, not one on IRO: Git Bash rewrote it. Quote a ~ path "
            f'("~/pi_prithiveen/..."), and put MSYS_NO_PATHCONV=1 before a command with a /home/... path.')
    path = relative_remote(remote)
    if path.startswith("~"):
        raise RuntimeError(f"REMOTE {remote}: write ~/... or /home/<user>/..., not ~<user>/...")
    norm = posixpath.normpath(path)
    if any(":" in p.split("/", 1)[0] for p in (path, norm)):     # the first folder, as written or normalised
        raise RuntimeError(f'REMOTE {remote} has a ":" in its first folder, like scp\'s HOST:PATH. Give the path '
                           'without the host ("~/pi_prithiveen/..."), and use --host instead.')
    parts = [p for p in norm.split("/") if p]
    if norm.startswith("/"):
        top = parts[2] if len(parts) > 2 and parts[0] == "home" else None
    elif parts[0] == "..":
        raise RuntimeError(f"REMOTE {remote} is outside the home folder; write ~/... or /home/<user>/...")
    else:
        top = parts[0]
    if top in PROTECTED:
        raise RuntimeError(f"REMOTE {remote} is inside ~/{top}: nothing may write to ~/pi, ~/pi2, ~/robot-venv "
                           f"or ~/esptool-venv")
    if posixpath.basename(path) in ("", ".", ".."):
        raise RuntimeError(f"REMOTE {remote} is a folder; give the path of the file on IRO")
    return norm


def sftp_batch(verb: str, local, remote: str) -> str:
    q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"{verb} \"{str(local).replace(chr(92), '/')}\" {q(remote)}\n"


def lfs_pointer(path: Path) -> bool:
    """True when the file is a Git LFS pointer, the small text file git keeps until `git lfs pull` brings the real
    one. Raises OSError for a missing file."""
    with open(path, "rb") as f:
        return f.read(len(LFS_POINTER)) == LFS_POINTER


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def human(n: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} bytes"


def last_line(text: str) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def explain(rc: int, err: str) -> str:
    """The exit code and the last line of stderr, for a message."""
    line = last_line(err)
    return f"rc {rc}: {line}" if line else f"rc {rc}"


def lasting_error(err: str) -> str | None:
    """The line of an ssh or sftp error that another try won't fix, if there is one."""
    for line in (err or "").splitlines():
        if any(mark in line for mark in LASTING):
            return line.strip()
    return None


def _say(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def send(local: Path, remote: str, run, retries=40, wait=5.0, sleep=time.sleep, host="iro", log=None) -> str:
    """Returns "same" (already there) or "sent". Raises RuntimeError on a refused REMOTE, a bad sha256, an error
    another try won't fix, or when out of tries. A .part that may still be good is kept, so running it again
    resumes. run(argv, input=None, timeout=None) -> (rc, stdout, stderr) runs a command, and raises Stalled past
    the timeout; the tests fake it. log(line) prints progress (default: stderr)."""
    say = log or _say
    local = Path(local)
    path = remote_path(remote)                       # before anything reaches IRO
    if lfs_pointer(local):
        raise RuntimeError(f"{local} is a Git LFS pointer, not the file: run `git lfs pull` in the laptop's checkout, "
                           "then run this again")
    part = path + ".part"
    size = local.stat().st_size
    tries = max(retries, 1)
    slow = SSH_TIMEOUT + size / DISK_RATE            # sha256sum or sync of the whole file on IRO
    q = shlex.quote
    say(f"{local.name}: {human(size)} to {host}:{path}")

    def ssh(cmd, timeout=SSH_TIMEOUT):
        # Tried again when the link failed and another try can help: ssh returned 255, or gave no answer in time.
        # Each command here can run twice: mkdir -p, stat, sha256sum, rm -f and sync, and the mv, whose failure is
        # checked against the sha256 of REMOTE.
        for n in range(1, tries + 1):
            try:
                rc, out, err = run(["ssh", "-n", *SSH_OPTS, host, cmd], timeout=timeout)
            except Stalled:
                why = f"no answer in {timeout:g} s"
            else:
                if rc != 255:
                    return rc, out, err
                stop = lasting_error(err)
                if stop:
                    raise RuntimeError(f"ssh to {host} failed: {stop}")
                why = explain(rc, err)
            if n < tries:
                say(f"  ssh to {host} failed ({why}); try {n + 1}/{tries} in {wait:g} s")
                sleep(wait)
        raise RuntimeError(f"ssh to {host} failed {tries} times ({why}): {cmd}")

    def remote_size(p):
        rc, out, _ = ssh("stat -c %s -- " + q(p))
        out = out.strip()
        return int(out) if rc == 0 and out.isascii() and out.isdigit() else -1

    def remote_sha(p):
        # From stdin, so the output never carries (or escapes) the name. (None, why) without a good answer.
        rc, out, err = ssh("sha256sum < " + q(p), timeout=slow)
        word = (out.split() or [""])[0]
        return (word, "") if rc == 0 and _SHA256.fullmatch(word) else (None, explain(rc, err))

    parent = posixpath.dirname(path)
    if parent not in ("", "/"):
        rc, _, err = ssh("mkdir -p -- " + q(parent))
        if rc != 0:
            raise RuntimeError(f"mkdir -p {parent} failed on {host} ({explain(rc, err)})")
    digest = sha256_file(local)
    if remote_sha(path)[0] == digest:
        return "same"

    have, n, last = remote_size(part), 0, ""         # then one size read after each try
    while True:
        if have > size:
            say(f"  {part} is bigger than {local.name}: deleting it and starting again")
            rc, _, err = ssh("rm -f -- " + q(part))
            if rc != 0:
                raise RuntimeError(f"rm -f {part} failed on {host} ({explain(rc, err)})")
            have = -1
        if have == size:
            break
        if n == tries:
            raise RuntimeError(f"{local.name}: not complete after {tries} tries, {human(max(have, 0))} of "
                               f"{human(size)} on {host} ({last}); run it again to resume")
        at = f"resuming at {human(have)} of {human(size)}" if have >= 0 else "starting from zero"
        if n:
            say(f"  try {n + 1}/{tries} in {wait:g} s, {at} ({last})")
            sleep(wait)
        elif have >= 0:
            say(f"  {at}")
        verb = "put" if have < 0 else "reput"
        rc, _, err = run(["sftp", *SSH_OPTS, "-b", "-", host], input=sftp_batch(verb, local, part), timeout=None)
        n += 1
        last = "sftp " + explain(rc, err)
        stop = lasting_error(err) if rc == 255 else None
        if stop:
            raise RuntimeError(f"sftp to {host} failed: {stop}")
        now = remote_size(part)
        if rc == 1 and now == have:                  # a refused write (a full disk, no permission): stop now
            raise RuntimeError(f"{local.name}: sftp failed and added nothing ({last}); {part} kept")
        have = now

    got, why = remote_sha(part)
    if got is None:
        raise RuntimeError(f"could not read the sha256 of {part} on {host} ({why}); run it again to check it")
    if got != digest:
        rc, _, err = ssh("rm -f -- " + q(part))
        fate = "deleted" if rc == 0 else f"not deleted ({explain(rc, err)})"
        raise RuntimeError(f"{local.name}: sha256 mismatch (laptop {digest}, {host} {got}); {part} {fate}")
    rc, _, err = ssh("sync -- " + q(part), timeout=slow)    # on disk before the rename: IRO runs on a phone charger
    if rc != 0:
        raise RuntimeError(f"sync of {part} failed on {host} ({explain(rc, err)}); not renamed")
    rc, _, err = ssh(f"mv -fT -- {q(part)} {q(path)}")      # -T: a REMOTE that is a folder is refused
    if rc != 0 and remote_sha(path)[0] != digest:          # a retried mv fails when the first one went through
        raise RuntimeError(f"mv -fT {part} {path} failed on {host} ({explain(rc, err)}); {part} kept")
    return "sent"


def send_models(root: Path, remote_root: str, run, **kw) -> dict:
    """Sends IRO_MODELS from root to the same relative paths under remote_root, in order. Every file is checked
    first: a missing one or a Git LFS pointer stops it before anything is sent. Then it stops at the first
    failure: its exception propagates, and the files before it stay in place."""
    root = Path(root)
    pointers = [rel for rel in IRO_MODELS if lfs_pointer(root / rel)]
    if pointers:
        raise RuntimeError(f"Git LFS pointers, not the models: {', '.join(pointers)}. Run `git lfs pull` in {root}, "
                           "then run this again; nothing was sent")
    out = {}
    for rel in IRO_MODELS:
        out[rel] = send(root / rel, posixpath.join(remote_root, rel), run, **kw)
        print(f"{out[rel]:5} {rel}", flush=True)
    return out


def main(argv=None, run=real_run) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="iro", help="ssh host alias (default iro)")
    ap.add_argument("--retries", type=int, default=40, help="tries per step (default 40)")
    ap.add_argument("--wait", type=float, default=5.0, help="seconds between tries (default 5)")
    ap.add_argument("--models", action="store_true", help="send the IRO model list: EDGEWATCH_ROOT REMOTE_ROOT")
    ap.add_argument("a", metavar="LOCAL|EDGEWATCH_ROOT")
    ap.add_argument("b", metavar="REMOTE|REMOTE_ROOT", help='a path on IRO; in Git Bash, quote it: "~/..."')
    args = ap.parse_args(argv)
    kw = dict(retries=args.retries, wait=args.wait, host=args.host)
    try:
        if args.models:
            send_models(Path(args.a), args.b, run, **kw)
        else:
            print(send(Path(args.a), args.b, run, **kw))
    except (RuntimeError, OSError) as e:
        print(f"iro_send: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
