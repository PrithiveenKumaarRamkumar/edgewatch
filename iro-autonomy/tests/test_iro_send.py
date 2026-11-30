"""iro_send.py: resumable, sha256-checked copies to IRO. A fake `run` plays IRO's file system, ssh and sftp,
with the messages real OpenSSH and GNU coreutils give: no network, no ssh."""
from __future__ import annotations

import hashlib
import importlib.util
import posixpath
import re
import shlex
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
_spec = importlib.util.spec_from_file_location("iro_send", HERE / "scripts" / "iro_send.py")
iro_send = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(iro_send)

RETINAFACE = "models/emotion/retinaface_mv1_0.25.onnx"
SSH_DOWN = "ssh: connect to host iro.local port 22: Connection timed out\n"
SSH_LOST = "Connection to iro.local closed by remote host.\n"
SFTP_DROP = "client_loop: send disconnect: Connection reset\nConnection closed\n"


def parents(path):
    """The folders a path needs: its parent and theirs, up to "" (the home folder) or "/"."""
    out, p = set(), posixpath.dirname(path)
    while p not in ("", "/"):
        out.add(p)
        p = posixpath.dirname(p)
    return out | {p}


class FakeRemote:
    """IRO: files as {path: bytes} (relative to the home folder, or absolute) and the folders that exist.

    - drops: per sftp call, in order, the fraction of the file on IRO when the link drops (rc 255); None completes.
    - full_at: IRO's disk is full once a .part holds this many bytes (sftp rc 1, "Failure").
    - corrupt: True, or a set of .part paths, whose bytes arrive with one bit flipped.
    - folders: folders that exist besides the files' own.
    - ssh_faults: {command: [fault, ...]}, used in order for each call of that command (mkdir, stat, sha256sum,
      rm, sync, mv): "before" (the link drops first: rc 255, nothing done), "after" (done, then the link drops),
      "stall" (done, then no answer: run raises Stalled at its timeout, as real_run does), None (normal), or an
      (rc, stdout, stderr) answer given instead.
    - sftp_faults: (rc, stderr) answers given instead of the next sftp calls' work.

    sftp refuses what real sftp refuses (seen with OpenSSH 9.5 and 10.6): a put into a folder that was never made
    and a reput onto a .part that is missing, the same size or bigger. Unknown commands fail the test."""

    def __init__(self, files=None, drops=(), corrupt=False, full_at=None, folders=(), ssh_faults=None,
                 sftp_faults=()):
        self.files = dict(files or {})
        self.folders = {f for p in [*self.files, *folders] for f in parents(p)} | set(folders)
        self.drops = list(drops)
        self.corrupt = corrupt
        self.full_at = full_at
        self.ssh_faults = {k: list(v) for k, v in (ssh_faults or {}).items()}
        self.sftp_faults = list(sftp_faults)
        self.calls = []        # (kind, argv, input, timeout)
        self.batches = []
        self.dirs = []         # mkdir -p arguments

    def run(self, argv, input=None, timeout=None):
        self.calls.append((argv[0], list(argv), input, timeout))
        if argv[0] == "sftp":
            return self._sftp(input)
        assert argv[0] == "ssh", argv
        return self._ssh(shlex.split(argv[-1]), timeout)

    def _ssh(self, cmd, timeout):
        queue = self.ssh_faults.get(cmd[0])
        fault = queue.pop(0) if queue else None
        if fault == "before":
            return 255, "", SSH_DOWN
        if isinstance(fault, tuple):
            return fault
        answer = self._do(cmd)
        if fault == "stall":
            raise iro_send.Stalled(f"ssh iro: no answer in {timeout} s")
        return (255, "", SSH_LOST) if fault == "after" else answer

    def _do(self, cmd):
        match cmd:
            case ["mkdir", "-p", "--", d]:
                self.dirs.append(d)
                self.folders |= {d} | parents(d)
                return 0, "", ""
            case ["stat", "-c", "%s", "--", p]:
                if p in self.files:
                    return 0, f"{len(self.files[p])}\n", ""
                return 1, "", f"stat: cannot statx '{p}': No such file or directory\n"
            case ["sha256sum", "<", p]:
                if p in self.files:
                    return 0, f"{hashlib.sha256(self.files[p]).hexdigest()}  -\n", ""
                if p in self.folders:
                    return 1, "", "sha256sum: -: Is a directory\n"
                return 1, "", f"bash: line 1: {p}: No such file or directory\n"
            case ["rm", "-f", "--", p]:
                self.files.pop(p, None)
                return 0, "", ""
            case ["sync", "--", p]:
                if p in self.files:
                    return 0, "", ""
                return 1, "", f"sync: error opening '{p}': No such file or directory\n"
            case ["mv", "-fT", "--", src, dst]:
                if dst in self.folders:
                    return 1, "", f"mv: cannot overwrite directory '{dst}' with non-directory\n"
                if src not in self.files:
                    return 1, "", f"mv: cannot stat '{src}': No such file or directory\n"
                self.files[dst] = self.files.pop(src)
                return 0, "", ""
        raise AssertionError(f"unexpected remote command {cmd}")

    def _sftp(self, batch):
        self.batches.append(batch)
        if self.sftp_faults:
            rc, err = self.sftp_faults.pop(0)
            return rc, "", err
        verb, local, remote = shlex.split(batch.strip())
        assert verb in ("put", "reput"), batch
        echo = "sftp> " + batch
        full = remote if remote.startswith("/") else "/home/irorobo/" + remote
        data = Path(local).read_bytes()
        if verb == "put":
            if posixpath.dirname(remote) not in self.folders | {"", "/"}:
                return 1, echo, f'dest open "{full}": No such file or directory\n'
            have = b""
        elif remote not in self.files:
            return 1, echo, "stat remote: No such file or directory\n"
        else:
            have = self.files[remote]
            if len(have) >= len(data):
                return 1, echo, f'resume "{local}": destination file same size or larger\n'
        frac = self.drops.pop(0) if self.drops else None
        end = len(data) if frac is None else int(len(data) * frac)
        chunk = data[len(have):end]
        if self.corrupt is True or (self.corrupt and remote in self.corrupt):
            chunk = chunk[:-1] + bytes([chunk[-1] ^ 1]) if chunk else chunk
        rc, err = (0, "") if frac is None else (255, SFTP_DROP)
        if self.full_at is not None and len(have) + len(chunk) > self.full_at:
            chunk = chunk[:max(self.full_at - len(have), 0)]
            rc, err = 1, f'write remote "{full}": Failure\n'
        self.files[remote] = have + chunk
        return rc, echo, err


DATA = bytes(range(256)) * 40          # 10,240 bytes


@pytest.fixture
def local(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(DATA)
    return p


def send(local, remote, fake, **kw):
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("log", lambda line: None)
    return iro_send.send(local, remote, fake.run, **kw)


def ssh_cmds(fake):
    return [argv[-1] for kind, argv, _, _ in fake.calls if kind == "ssh"]


def verbs(fake):
    return [b.split()[0] for b in fake.batches]


def model_tree(root):
    for rel in iro_send.IRO_MODELS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    return root


# --- the transfer ---

def test_send_fresh(local):
    fake = FakeRemote()
    assert send(local, "d/f.bin", fake) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert fake.dirs == ["d"]
    assert verbs(fake) == ["put"]


def test_send_resumes_after_drop(local):
    fake = FakeRemote(drops=[0.4])
    waits, lines = [], []
    assert send(local, "d/f.bin", fake, sleep=waits.append, wait=7.0, log=lines.append) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert verbs(fake) == ["put", "reput"]
    assert waits == [7.0]
    assert lines == ["f.bin: 10.2 kB to iro:d/f.bin",
                     "  try 2/40 in 7 s, resuming at 4.1 kB of 10.2 kB (sftp rc 255: Connection closed)"]


def test_send_reads_the_part_size_once_per_try(local):
    fake = FakeRemote(drops=[0.4, 0.7])
    assert send(local, "d/f.bin", fake) == "sent"
    assert verbs(fake) == ["put", "reput", "reput"]
    assert sum(c.startswith("stat ") for c in ssh_cmds(fake)) == 1 + 3      # once before, then once per try


def test_send_resumes_a_part_from_an_earlier_run(local):
    fake = FakeRemote({"d/f.bin.part": DATA[:3000]})
    lines = []
    assert send(local, "d/f.bin", fake, log=lines.append) == "sent"
    assert verbs(fake) == ["reput"]
    assert "  resuming at 3.0 kB of 10.2 kB" in lines


def test_send_restarts_when_part_too_big(local):
    fake = FakeRemote({"d/f.bin.part": DATA + b"junk"})
    assert send(local, "d/f.bin", fake) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert verbs(fake) == ["put"]


def test_send_sha_mismatch_raises_and_removes_part(local):
    fake = FakeRemote(corrupt=True)
    with pytest.raises(RuntimeError, match="sha256 mismatch.*deleted"):
        send(local, "d/f.bin", fake)
    assert fake.files == {}
    assert not any(c.startswith("mv") for c in ssh_cmds(fake))


def test_send_same_skips(local):
    fake = FakeRemote({"d/f.bin": DATA})
    assert send(local, "d/f.bin", fake) == "same"
    assert fake.batches == []


def test_send_gives_up_after_retries(local):
    fake = FakeRemote(drops=[0.1] * 10)
    waits = []
    with pytest.raises(RuntimeError, match=r"not complete after 3 tries, 1\.0 kB of 10\.2 kB on iro "
                                           r"\(sftp rc 255: Connection closed\); run it again to resume"):
        send(local, "d/f.bin", fake, retries=3, sleep=waits.append)
    assert len(fake.batches) == 3 and waits == [5.0, 5.0]
    assert fake.files == {"d/f.bin.part": DATA[:1024]}           # kept, to resume


def test_existing_other_file_is_replaced_only_after_check(local):
    fake = FakeRemote({"d/f.bin": b"old"}, corrupt=True)
    with pytest.raises(RuntimeError):
        send(local, "d/f.bin", fake)
    assert fake.files == {"d/f.bin": b"old"}


def test_fake_sftp_refuses_what_real_sftp_refuses(local):
    fake = FakeRemote({"d/same.part": DATA, "d/big.part": DATA + b"x"})
    batch = lambda verb, remote: iro_send.sftp_batch(verb, local, remote)
    assert fake.run(["sftp"], input=batch("put", "never/made.part"))[0] == 1
    assert fake.run(["sftp"], input=batch("reput", "d/missing.part"))[0] == 1
    assert fake.run(["sftp"], input=batch("reput", "d/same.part"))[0] == 1
    assert fake.run(["sftp"], input=batch("reput", "d/big.part"))[0] == 1
    assert fake.files == {"d/same.part": DATA, "d/big.part": DATA + b"x"}


# --- failures: fast, and explained ---

def test_sftp_failure_that_adds_nothing_stops_early(local):
    # A full disk: the first try writes some and fails (rc 1), and the second adds nothing. Stop, not 40 tries.
    fake = FakeRemote(full_at=6000)
    with pytest.raises(RuntimeError, match=r'added nothing \(sftp rc 1: write remote "/home/irorobo/d/f.bin.part": '
                                           r'Failure\); d/f.bin.part kept'):
        send(local, "d/f.bin", fake)
    assert verbs(fake) == ["put", "reput"]
    assert fake.files == {"d/f.bin.part": DATA[:6000]}


def test_sftp_refused_on_the_first_try_stops_at_once(local):
    fake = FakeRemote(sftp_faults=[(1, 'dest open "/home/irorobo/d/f.bin.part": Permission denied\n')])
    with pytest.raises(RuntimeError, match="added nothing.*Permission denied"):
        send(local, "d/f.bin", fake)
    assert len(fake.batches) == 1


def test_sftp_login_failure_stops_at_once(local):
    fake = FakeRemote(sftp_faults=[(255, "irorobo@iro.local: Permission denied (publickey).\nConnection closed\n")])
    with pytest.raises(RuntimeError, match=r"sftp to iro failed: irorobo@iro\.local: Permission denied \(publickey\)"):
        send(local, "d/f.bin", fake)
    assert len(fake.batches) == 1


def test_ssh_tries_again_after_a_drop(local):
    fake = FakeRemote(ssh_faults={"mkdir": ["before", "before"], "stat": ["before"]})
    waits, lines = [], []
    assert send(local, "d/f.bin", fake, sleep=waits.append, log=lines.append) == "sent"
    assert waits == [5.0] * 3
    assert sum(c.startswith("mkdir ") for c in ssh_cmds(fake)) == 3
    assert lines[1] == ("  ssh to iro failed (rc 255: ssh: connect to host iro.local port 22: Connection timed out); "
                        "try 2/40 in 5 s")


def test_ssh_gives_up_after_retries(local):
    fake = FakeRemote(ssh_faults={"mkdir": ["before"] * 5})
    waits = []
    with pytest.raises(RuntimeError, match=r"ssh to iro failed 3 times \(rc 255: ssh: connect to host iro\.local "
                                           r"port 22: Connection timed out\): mkdir -p -- d"):
        send(local, "d/f.bin", fake, retries=3, sleep=waits.append)
    assert waits == [5.0, 5.0] and fake.batches == []


@pytest.mark.parametrize("files,faults", [
    ({}, {"stat": [None, "stall"]}),                        # the size read right after the sftp drop
    ({}, {"mkdir": ["stall"]}),
    ({}, {"sha256sum": [None, "stall"]}),                   # the hash of the .part
    ({"d/f.bin.part": DATA + b"junk"}, {"rm": ["stall"]}),  # deleting a .part bigger than the file
    ({}, {"sync": ["stall"]}),
    ({}, {"mv": ["stall"]}),                                # it went through: the sha256 of d/f.bin shows it
])
def test_stalled_ssh_call_is_tried_again(local, files, faults):
    # No answer before the timeout is tried again, like an rc 255: each of these commands can run twice.
    fake = FakeRemote(files, drops=[0.4], ssh_faults=faults)
    lines = []
    assert send(local, "d/f.bin", fake, log=lines.append) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    (cmd,) = faults
    timeout = iro_send.SSH_TIMEOUT + (len(DATA) / iro_send.DISK_RATE if cmd in ("sha256sum", "sync") else 0)
    assert [line for line in lines if "ssh to" in line] == \
        [f"  ssh to iro failed (no answer in {timeout:g} s); try 2/40 in 5 s"]


def test_ssh_that_always_stalls_gives_up(local):
    fake = FakeRemote(ssh_faults={"mkdir": ["stall"] * 5})
    waits, lines = [], []
    with pytest.raises(RuntimeError, match=r"^ssh to iro failed 3 times \(no answer in 120 s\): mkdir -p -- d$"):
        send(local, "d/f.bin", fake, retries=3, sleep=waits.append, log=lines.append)
    assert waits == [5.0, 5.0] and fake.batches == []
    assert [(argv[-1], timeout) for _, argv, _, timeout in fake.calls] == [("mkdir -p -- d", 120.0)] * 3
    assert lines[1:] == ["  ssh to iro failed (no answer in 120 s); try 2/3 in 5 s",
                         "  ssh to iro failed (no answer in 120 s); try 3/3 in 5 s"]


@pytest.mark.parametrize("err", ["irorobo@iro.local: Permission denied (publickey).\n",
                                 "Host key verification failed.\n"])
def test_lasting_ssh_failure_stops_at_once(local, err):
    fake = FakeRemote(ssh_faults={"mkdir": [(255, "", err)]})
    waits = []
    with pytest.raises(RuntimeError, match=re.escape(f"ssh to iro failed: {err.strip()}")):
        send(local, "d/f.bin", fake, sleep=waits.append)
    assert len(fake.calls) == 1 and waits == []


def test_unresolved_name_is_tried_again(local):
    # iro.local is mDNS, which a flaky hotspot loses for a while: not a lasting fault.
    fake = FakeRemote(ssh_faults={"mkdir": [(255, "", "ssh: Could not resolve hostname iro.local: "
                                                     "Name or service not known\n")]})
    assert send(local, "d/f.bin", fake) == "sent"


def test_remote_failure_shows_the_last_stderr_line(local):
    full = "mkdir: cannot create directory ‘d’: No space left on device\n"
    fake = FakeRemote(ssh_faults={"mkdir": [(1, "", full)]})
    with pytest.raises(RuntimeError, match="mkdir -p d failed on iro \\(rc 1: mkdir: .*No space left on device\\)"):
        send(local, "d/f.bin", fake)
    assert fake.batches == []


def test_ssh_never_prompts_or_reads_stdin_and_has_a_timeout(local):
    fake = FakeRemote()
    send(local, "d/f.bin", fake)
    slow = iro_send.SSH_TIMEOUT + len(DATA) / iro_send.DISK_RATE
    assert slow > iro_send.SSH_TIMEOUT
    for kind, argv, _, timeout in fake.calls:
        assert "BatchMode=yes" in argv and "ServerAliveInterval=15" in argv
        if kind == "sftp":
            assert "-n" not in argv and timeout is None
        else:
            assert argv[1] == "-n"
            heavy = argv[-1].startswith(("sha256sum ", "sync "))
            assert timeout == (slow if heavy else iro_send.SSH_TIMEOUT), argv[-1]


def test_ssh_timeout_outlasts_ssh_itself():
    # ssh ends a dead link with rc 255 within ConnectTimeout + ServerAliveInterval x (ServerAliveCountMax + 1). The
    # timeout must come later, or it cuts in first (Git's ssh, measured: 20.3 s with no banner, 60.3 s after one).
    opts = dict(opt.split("=") for opt in iro_send.SSH_OPTS[1::2])
    alive = int(opts["ServerAliveInterval"]) * (int(opts["ServerAliveCountMax"]) + 1)
    longest = int(opts["ConnectTimeout"]) + alive
    assert iro_send.SSH_TIMEOUT > longest
    assert (longest, iro_send.SSH_TIMEOUT) == (95, 120)


def test_real_run_keeps_stderr():
    code = "import sys; sys.stdout.write('out'); sys.stderr.buffer.write('a\\n‘b’\\n'.encode()); sys.exit(3)"
    assert iro_send.real_run([sys.executable, "-c", code], timeout=60) == (3, "out", "a\n‘b’\n")


def test_real_run_timeout_is_an_error():
    # Stalled, which ssh() tries again; a RuntimeError for any other caller.
    assert issubclass(iro_send.Stalled, RuntimeError)
    with pytest.raises(iro_send.Stalled, match=r"no answer in 0\.5 s .*run it again"):
        iro_send.real_run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.5)


# --- the hash, the sync and the rename ---

def test_remote_hash_is_read_from_stdin_and_must_be_64_hex(local):
    fake = FakeRemote(ssh_faults={"sha256sum": [None, (0, "deadbeef  -\n", "")]})
    with pytest.raises(RuntimeError, match="could not read the sha256 of d/f.bin.part"):
        send(local, "d/f.bin", fake)
    assert fake.files == {"d/f.bin.part": DATA}                  # kept, not taken for a mismatch
    assert [c for c in ssh_cmds(fake) if "sha256sum" in c] == ["sha256sum < d/f.bin", "sha256sum < d/f.bin.part"]
    assert send(local, "d/f.bin", fake) == "sent"                # running it again checks it, with no new transfer
    assert len(fake.batches) == 1


def test_part_is_synced_then_renamed(local):
    fake = FakeRemote()
    send(local, "d/f.bin", fake)
    assert ssh_cmds(fake)[-3:] == ["sha256sum < d/f.bin.part", "sync -- d/f.bin.part",
                                   "mv -fT -- d/f.bin.part d/f.bin"]


def test_failed_sync_renames_nothing(local):
    fake = FakeRemote(ssh_faults={"sync": [(1, "", "sync: error syncing 'd/f.bin.part': Input/output error\n")]})
    with pytest.raises(RuntimeError, match="sync of d/f.bin.part failed on iro .*Input/output error"):
        send(local, "d/f.bin", fake)
    assert fake.files == {"d/f.bin.part": DATA}


def test_rename_that_went_through_before_a_drop_counts(local):
    fake = FakeRemote(ssh_faults={"mv": ["after"]})
    assert send(local, "d/f.bin", fake) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert sum(c.startswith("mv ") for c in ssh_cmds(fake)) == 2


def test_remote_that_is_a_folder_is_not_replaced(local):
    fake = FakeRemote(folders=["d/f.bin"])
    with pytest.raises(RuntimeError, match="cannot overwrite directory.*d/f.bin.part kept"):
        send(local, "d/f.bin", fake)
    assert fake.files == {"d/f.bin.part": DATA}
    assert "d/f.bin" in fake.folders


# --- paths ---

def test_batch_quotes_windows_path():
    assert iro_send.sftp_batch("put", r"C:\Users\a b\x.onnx", "d/x.onnx.part") == \
        'put "C:/Users/a b/x.onnx" "d/x.onnx.part"\n'


def test_remote_tilde_becomes_relative(local):
    fake = FakeRemote()
    assert send(local, "~/pi_prithiveen/x", fake) == "sent"
    assert "pi_prithiveen/x" in fake.files
    assert all("~" not in cmd for cmd in ssh_cmds(fake))
    # Only the remote side of the batch: the local path may hold a ~ of its own (a Windows 8.3 name).
    assert [shlex.split(b)[2] for b in fake.batches] == ["pi_prithiveen/x.part"]
    assert fake.dirs == ["pi_prithiveen"]


def test_remote_path_with_space_is_quoted_for_the_shell(local):
    fake = FakeRemote()
    send(local, "my dir/f.bin", fake)
    assert fake.files == {"my dir/f.bin": DATA}
    assert fake.dirs == ["my dir"]


@pytest.mark.parametrize("remote", [
    "C:/Users/TEMP.NUNET.000/pi_prithiveen/edgewatch",                     # "~/pi_prithiveen/edgewatch", unquoted
    "C:/Users/TEMP.NUNET.000/AppData/Local/Programs/Git/home/irorobo/x",   # /home/irorobo/x
    "/c/Users/TEMP.NUNET.000/pi_prithiveen/x",                             # MSYS_NO_PATHCONV=1 with ~ unquoted
    "c:x",
    "pi_prithiveen\\edgewatch\\x",
])
def test_git_bash_rewritten_remote_is_refused(local, remote):
    # Checked before the scp-style check: C: and c:x have a ":" in their first folder too.
    fake = FakeRemote()
    with pytest.raises(RuntimeError, match=r'Git Bash rewrote it\. Quote a ~ path \("~/pi_prithiveen/\.\.\."\), '
                                           r"and put MSYS_NO_PATHCONV=1 before a command with a /home/\.\.\. path"):
        send(local, remote, fake)
    assert fake.calls == []


@pytest.mark.parametrize("remote", [
    "~/pi", "~/pi/", "~/pi/x", "~/./pi/x", "~//pi/x", "pi/x", "./pi/x", "~/pi_prithiveen/../pi/x",
    "~/pi2/x", "~/robot-venv/bin/x", "~/esptool-venv/x",
    "/home/irorobo/pi/x", "/home/irorobo/./pi2/x", "//home/irorobo/pi/x", "/home/someone/robot-venv/x",
])
def test_protected_folders_are_refused(local, remote):
    fake = FakeRemote()
    with pytest.raises(RuntimeError, match="nothing may write to ~/pi, ~/pi2, ~/robot-venv or ~/esptool-venv"):
        send(local, remote, fake)
    assert fake.calls == []


@pytest.mark.parametrize("remote,why", [
    ("../irorobo/pi/x", "outside the home folder"),
    ("~irorobo/pi/x", "not ~<user>"),
    ("~/pi_prithiveen/", "is a folder"),
    ("~/pi_prithiveen/.", "is a folder"),
    ("~", "is a folder"),
])
def test_other_unusable_remotes_are_refused(local, remote, why):
    fake = FakeRemote()
    with pytest.raises(RuntimeError, match=why):
        send(local, remote, fake)
    assert fake.calls == []


@pytest.mark.parametrize("remote", [
    "iro:~/pi_prithiveen/x",                    # scp's HOST:PATH, which Git Bash passes on unchanged
    "iro:/home/irorobo/pi_prithiveen/x",
    "irorobo@iro.local:pi_prithiveen/x",
    "iro:x.bin",
    "iro:~/../pi_prithiveen/x",                 # as written (normalising would drop the host)
    "./iro:pi_prithiveen/x",                    # normalised (as written, the first folder is .)
])
def test_scp_style_remote_is_refused(local, remote):
    fake = FakeRemote()
    with pytest.raises(RuntimeError) as e:
        send(local, remote, fake)
    assert str(e.value) == (f'REMOTE {remote} has a ":" in its first folder, like scp\'s HOST:PATH. Give the path '
                            'without the host ("~/pi_prithiveen/..."), and use --host instead.')
    assert fake.calls == []


@pytest.mark.parametrize("remote,path", [
    ("~/pi_prithiveen/x", "pi_prithiveen/x"),
    ("~/pi_prithiveen/a:b", "pi_prithiveen/a:b"),           # a : below the first folder is a name
    ("~/pi2x/x", "pi2x/x"),
    ("~/robot-venv2/x", "robot-venv2/x"),
    ("~/esptool-venv.old/x", "esptool-venv.old/x"),
    ("~/pi_prithiveen/pi/x", "pi_prithiveen/pi/x"),
    ("pi_prithiveen//./x", "pi_prithiveen/x"),
    ("/home/irorobo/pi_prithiveen/x", "/home/irorobo/pi_prithiveen/x"),
    ("/tmp/pi/x", "/tmp/pi/x"),
])
def test_usable_remotes(remote, path):
    assert iro_send.remote_path(remote) == path


# --- the model list ---

def installer_models():
    """The model files install_checks.sh requires: model_check's (both emotion models, YOLO) and laya_check's."""
    text = (HERE / "scripts" / "install_checks.sh").read_text(encoding="utf-8")
    paths = set(re.findall(r"models/[\w/.-]+?\.onnx", text))
    laya = re.search(r'local dir="\$\{1-\}/(models/[\w/]+)"', text).group(1)
    names = re.search(r"for name in ([^;]+); do", text).group(1).split()
    return paths | {f"{laya}/{name}" for name in names}


def test_models_list_matches_profiles():
    required = installer_models()
    assert len(required) == 8, required
    assert required <= set(iro_send.IRO_MODELS)
    assert len(iro_send.IRO_MODELS) == len(set(iro_send.IRO_MODELS))
    # The one file beyond the installer's checks is the fallback detector the IRO profile says to copy.
    assert set(iro_send.IRO_MODELS) - required == {RETINAFACE}
    assert RETINAFACE in (REPO / "configs" / "iro_deepface.yaml").read_text(encoding="utf-8")


def test_models_are_in_the_checkout():
    pointers = []
    for rel in iro_send.IRO_MODELS:
        p = REPO / rel
        assert p.is_file(), f"{rel} is not in the checkout"
        with open(p, "rb") as f:
            head = f.read(40)
        if head.startswith(b"version https://git-lfs"):
            pointers.append(rel)
        else:
            assert p.stat().st_size > 0, rel
    if pointers:
        pytest.skip(f"Git LFS pointers, not the files: {', '.join(pointers)}")


def test_send_models_uses_same_relative_paths(tmp_path):
    fake = FakeRemote()
    results = iro_send.send_models(model_tree(tmp_path), "~/pi_prithiveen/edgewatch", fake.run,
                                   sleep=lambda s: None, log=lambda line: None)
    assert set(fake.files) == {"pi_prithiveen/edgewatch/" + r for r in iro_send.IRO_MODELS}
    assert set(results.values()) == {"sent"}


POINTER = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 780000000\n"


def test_a_git_lfs_pointer_is_not_sent(tmp_path):
    p = tmp_path / "model_int8.onnx"
    p.write_bytes(POINTER)
    fake = FakeRemote()
    with pytest.raises(RuntimeError, match=r"model_int8\.onnx is a Git LFS pointer, not the file: run `git lfs pull`"):
        send(p, "~/pi_prithiveen/edgewatch/models/laya/en/model_int8.onnx", fake)
    assert fake.calls == []


def test_send_models_checks_for_git_lfs_pointers_before_sending_anything(tmp_path, capsys):
    root = model_tree(tmp_path)
    for rel in ("models/laya/en/model_int8.onnx", "models/laya/en/tokenizer_config.json"):   # after five good files
        (root / rel).write_bytes(POINTER)
    fake = FakeRemote()
    with pytest.raises(RuntimeError, match="nothing was sent$"):
        iro_send.send_models(root, "~/pi_prithiveen/edgewatch", fake.run, sleep=lambda s: None, log=lambda line: None)
    assert fake.calls == []
    assert iro_send.main(["--models", str(root), "~/pi_prithiveen/edgewatch"], run=fake.run) == 1
    assert capsys.readouterr().err.startswith(
        "iro_send: Git LFS pointers, not the models: models/laya/en/model_int8.onnx, "
        "models/laya/en/tokenizer_config.json. Run `git lfs pull` in ")
    assert fake.calls == []


def test_send_models_stops_at_the_first_failure(tmp_path):
    fake = FakeRemote(corrupt={"pi_prithiveen/edgewatch/" + iro_send.IRO_MODELS[2] + ".part"})
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        iro_send.send_models(model_tree(tmp_path), "~/pi_prithiveen/edgewatch", fake.run,
                             sleep=lambda s: None, log=lambda line: None)
    assert set(fake.files) == {"pi_prithiveen/edgewatch/" + r for r in iro_send.IRO_MODELS[:2]}
    assert len(fake.batches) == 3                               # nothing after the failed file


# --- the command ---

def test_main_exit_codes(local, tmp_path, capsys):
    fake = FakeRemote()
    assert iro_send.main([str(local), "~/pi_prithiveen/f.bin"], run=fake.run) == 0
    out, err = capsys.readouterr()
    assert out == "sent\n" and err == "f.bin: 10.2 kB to iro:pi_prithiveen/f.bin\n"
    assert iro_send.main([str(local), "~/pi_prithiveen/f.bin"], run=fake.run) == 0
    assert capsys.readouterr().out == "same\n"
    assert iro_send.main([str(local), "~/pi/f.bin"], run=fake.run) == 1
    assert capsys.readouterr().err.startswith("iro_send: REMOTE ~/pi/f.bin is inside ~/pi")
    assert iro_send.main([str(tmp_path / "missing.bin"), "x.bin"], run=fake.run) == 1
    assert "missing.bin" in capsys.readouterr().err
    assert iro_send.main([str(local), "x.bin"], run=FakeRemote(corrupt=True).run) == 1
    assert "sha256 mismatch" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:                        # bad usage: argparse's 2
        iro_send.main([str(local)], run=fake.run)
    assert e.value.code == 2


def test_main_models(tmp_path, capsys):
    fake = FakeRemote()
    assert iro_send.main(["--models", str(model_tree(tmp_path)), "~/pi_prithiveen/edgewatch"], run=fake.run) == 0
    assert capsys.readouterr().out.splitlines() == [f"sent  {rel}" for rel in iro_send.IRO_MODELS]
    with pytest.raises(SystemExit):
        iro_send.main(["--models", str(tmp_path)], run=fake.run)
