#!/usr/bin/env python3
"""Copy big files from the laptop to IRO over a flaky link: resumable, and checked with sha256.

    python iro-autonomy/scripts/iro_send.py [--host iro] [--retries 40] [--wait 5] LOCAL REMOTE
    python iro-autonomy/scripts/iro_send.py [--host iro] --models EDGEWATCH_ROOT REMOTE_ROOT

The file goes to REMOTE.part with sftp's put, then reput after each drop, until the sizes match. The sha256
is compared on both ends, and only a match is renamed into place. A mismatch deletes the .part and fails.
Runs on the laptop (Python 3.11+, standard library, OpenSSH's ssh and sftp). Nothing here uses sudo.
"""
from __future__ import annotations

import argparse
import hashlib
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

# The files IRO's profiles need (configs/iro_fer.yaml, configs/iro_deepface.yaml, decision/laya.py).
IRO_MODELS = (
    "models/emotion/face_detection_yunet_2023mar.onnx",
    "models/emotion/ferplus_pd.onnx",
    "models/emotion/facial_expression_model_weights.onnx",
    "models/yolo/yolov8n_320.onnx",
    "models/laya/en/model_int8.onnx",
    "models/laya/en/tokenizer.json",
    "models/laya/en/tokenizer_config.json",
    "models/laya/en/rl_agent_config.json",
)

# Detect a dead link in about a minute instead of hanging.
SSH_OPTS = ("-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4")


def real_run(argv, input=None):
    p = subprocess.run(list(argv), input=input, capture_output=True, text=True)
    return p.returncode, p.stdout


def relative_remote(path: str) -> str:
    """Strip a leading ~/ : ssh and sftp both start in the home folder, and a quoted ~ is not expanded."""
    if path == "~":
        return "."
    while path.startswith("~/"):
        path = path[2:]
    return path or "."


def sftp_batch(verb: str, local, remote: str) -> str:
    q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return f"{verb} \"{str(local).replace(chr(92), '/')}\" {q(remote)}\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def send(local: Path, remote: str, run, retries=40, wait=5.0, sleep=time.sleep, host="iro") -> str:
    """Returns "same" (already there) or "sent". Raises RuntimeError on a bad sha256 or when out of retries."""
    local = Path(local)
    remote = relative_remote(remote)
    part = remote + ".part"
    size = local.stat().st_size

    def ssh(cmd):
        # Retry only when the link itself dropped (ssh returns 255).
        for _ in range(max(retries, 1)):
            rc, out = run(["ssh", *SSH_OPTS, host, cmd])
            if rc != 255:
                return rc, out
            sleep(wait)
        raise RuntimeError(f"ssh to {host} kept failing (out of retries): {cmd}")

    def remote_size(path):
        rc, out = ssh("stat -c %s " + shlex.quote(path))
        try:
            return int(out.strip()) if rc == 0 else -1
        except ValueError:
            return -1

    def remote_sha(path):
        rc, out = ssh("sha256sum " + shlex.quote(path))
        return out.split()[0] if rc == 0 and out.split() else None

    parent = str(PurePosixPath(remote).parent)
    if parent not in (".", ""):
        rc, _ = ssh("mkdir -p " + shlex.quote(parent))
        if rc != 0:
            raise RuntimeError(f"mkdir -p {parent} failed on {host}")
    digest = sha256_file(local)
    if remote_sha(remote) == digest:
        return "same"

    for attempt in range(max(retries, 1)):
        have = remote_size(part)
        if have > size:
            ssh("rm -f " + shlex.quote(part))
            have = -1
        if have == size:
            break
        verb = "put" if have < 0 else "reput"
        run(["sftp", *SSH_OPTS, "-b", "-", host], input=sftp_batch(verb, local, part))
        if remote_size(part) == size:
            break
        sleep(wait)
    else:
        raise RuntimeError(f"{local.name}: not complete after {retries} retries; run it again to resume")

    got = remote_sha(part)
    if got != digest:
        ssh("rm -f " + shlex.quote(part))
        raise RuntimeError(f"{local.name}: sha256 mismatch (local {digest}, remote {got}); .part deleted")
    rc, _ = ssh(f"mv -f {shlex.quote(part)} {shlex.quote(remote)}")
    if rc != 0:
        raise RuntimeError(f"mv of {part} failed on {host}")
    return "sent"


def send_models(root: Path, remote_root: str, run, **kw) -> dict:
    root = Path(root)
    out = {}
    for rel in IRO_MODELS:
        out[rel] = send(root / rel, remote_root.rstrip("/") + "/" + rel, run, **kw)
        print(f"{out[rel]:5} {rel}", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="iro", help="ssh host alias (default iro)")
    ap.add_argument("--retries", type=int, default=40)
    ap.add_argument("--wait", type=float, default=5.0, help="seconds between tries")
    ap.add_argument("--models", action="store_true", help="send the IRO model list: EDGEWATCH_ROOT REMOTE_ROOT")
    ap.add_argument("a", metavar="LOCAL|EDGEWATCH_ROOT")
    ap.add_argument("b", metavar="REMOTE|REMOTE_ROOT")
    args = ap.parse_args(argv)
    kw = dict(retries=args.retries, wait=args.wait, host=args.host)
    try:
        if args.models:
            send_models(Path(args.a), args.b, real_run, **kw)
        else:
            print(send(Path(args.a), args.b, real_run, **kw))
    except (RuntimeError, OSError) as e:
        print(f"iro_send: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
