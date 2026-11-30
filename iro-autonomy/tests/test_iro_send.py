"""iro_send.py: resumable, sha256-checked copies to IRO. A fake `run` plays the remote file system:
no network, no ssh."""
from __future__ import annotations

import hashlib
import importlib.util
import shlex
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
_spec = importlib.util.spec_from_file_location("iro_send", HERE / "scripts" / "iro_send.py")
iro_send = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(iro_send)


class FakeRemote:
    """Remote files as {relative path: bytes}. `drops` lists, per put/reput call in order, the fraction of
    the file to leave on the remote before the link drops (rc 255); None completes the call."""

    def __init__(self, files=None, drops=(), corrupt=False):
        self.files = dict(files or {})
        self.drops = list(drops)
        self.corrupt = corrupt
        self.calls = []        # (kind, argv, input)
        self.batches = []
        self.dirs = []

    def run(self, argv, input=None):
        self.calls.append((argv[0], list(argv), input))
        if argv[0] == "sftp":
            return self._sftp(input)
        return self._ssh(shlex.split(argv[-1]))

    def _ssh(self, cmd):
        if cmd[:2] == ["mkdir", "-p"]:
            self.dirs.append(cmd[2])
            return 0, ""
        if cmd[:3] == ["stat", "-c", "%s"]:
            if cmd[3] in self.files:
                return 0, f"{len(self.files[cmd[3]])}\n"
            return 1, ""
        if cmd[0] == "sha256sum":
            if cmd[1] in self.files:
                return 0, f"{hashlib.sha256(self.files[cmd[1]]).hexdigest()}  {cmd[1]}\n"
            return 1, ""
        if cmd[:2] == ["mv", "-f"]:
            self.files[cmd[3]] = self.files.pop(cmd[2])
            return 0, ""
        if cmd[:2] == ["rm", "-f"]:
            self.files.pop(cmd[2], None)
            return 0, ""
        raise AssertionError(f"unexpected remote command {cmd}")

    def _sftp(self, batch):
        self.batches.append(batch)
        verb, local, remote = shlex.split(batch.strip())
        data = Path(local).read_bytes()
        have = self.files.get(remote, b"") if verb == "reput" else b""
        assert verb in ("put", "reput")
        assert verb == "put" or remote in self.files, "reput needs a partial file"
        frac = self.drops.pop(0) if self.drops else None
        end = len(data) if frac is None else int(len(data) * frac)
        chunk = data[len(have):end]
        if self.corrupt:
            chunk = chunk[:-1] + bytes([chunk[-1] ^ 1]) if chunk else chunk
        self.files[remote] = have + chunk
        return (0 if frac is None else 255), ""


DATA = bytes(range(256)) * 40


@pytest.fixture
def local(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(DATA)
    return p


def send(local, remote, fake, **kw):
    kw.setdefault("sleep", lambda s: None)
    return iro_send.send(local, remote, fake.run, **kw)


def test_send_fresh(local):
    fake = FakeRemote()
    assert send(local, "d/f.bin", fake) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert fake.dirs == ["d"]
    assert fake.batches[0].startswith("put ")


def test_send_resumes_after_drop(local):
    fake = FakeRemote(drops=[0.4])
    waits = []
    assert send(local, "d/f.bin", fake, sleep=waits.append, wait=7.0) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert [b.split()[0] for b in fake.batches] == ["put", "reput"]
    assert waits == [7.0]


def test_send_restarts_when_part_too_big(local):
    fake = FakeRemote({"d/f.bin.part": DATA + b"junk"})
    assert send(local, "d/f.bin", fake) == "sent"
    assert fake.files == {"d/f.bin": DATA}
    assert [b.split()[0] for b in fake.batches] == ["put"]


def test_send_sha_mismatch_raises_and_removes_part(local):
    fake = FakeRemote(corrupt=True)
    with pytest.raises(RuntimeError, match="sha256"):
        send(local, "d/f.bin", fake)
    assert fake.files == {}
    assert not any(c[1][-1].startswith("mv") for c in fake.calls if c[0] == "ssh")


def test_send_same_skips(local):
    fake = FakeRemote({"d/f.bin": DATA})
    assert send(local, "d/f.bin", fake) == "same"
    assert fake.batches == []


def test_send_gives_up_after_retries(local):
    fake = FakeRemote(drops=[0.1] * 10)
    with pytest.raises(RuntimeError, match="retries"):
        send(local, "d/f.bin", fake, retries=3)
    assert len(fake.batches) == 3
    assert "d/f.bin" not in fake.files


def test_existing_other_file_is_replaced_only_after_check(local):
    fake = FakeRemote({"d/f.bin": b"old"}, corrupt=True)
    with pytest.raises(RuntimeError):
        send(local, "d/f.bin", fake)
    assert fake.files == {"d/f.bin": b"old"}


def test_batch_quotes_windows_path():
    assert iro_send.sftp_batch("put", r"C:\Users\a b\x.onnx", "d/x.onnx.part") == \
        'put "C:/Users/a b/x.onnx" "d/x.onnx.part"\n'


def test_remote_tilde_becomes_relative(local):
    fake = FakeRemote()
    assert send(local, "~/pi_prithiveen/x", fake) == "sent"
    assert "pi_prithiveen/x" in fake.files
    for kind, argv, inp in fake.calls:
        text = argv[-1] if kind == "ssh" else inp
        assert "~" not in text
    assert fake.dirs == ["pi_prithiveen"]


def test_remote_path_with_space_is_quoted_for_the_shell(local):
    fake = FakeRemote()
    send(local, "my dir/f.bin", fake)
    assert fake.files == {"my dir/f.bin": DATA}
    assert fake.dirs == ["my dir"]


def test_models_list_matches_profiles():
    expected = {
        "models/emotion/face_detection_yunet_2023mar.onnx", "models/emotion/ferplus_pd.onnx",
        "models/emotion/facial_expression_model_weights.onnx", "models/yolo/yolov8n_320.onnx",
        "models/laya/en/model_int8.onnx", "models/laya/en/tokenizer.json",
        "models/laya/en/tokenizer_config.json", "models/laya/en/rl_agent_config.json"}
    assert set(iro_send.IRO_MODELS) == expected
    for rel in iro_send.IRO_MODELS:
        p = REPO / rel
        if not p.is_file():
            pytest.skip(f"{rel} is not on this checkout")
        if p.read_bytes()[:40].startswith(b"version https://git-lfs"):
            pytest.skip(f"{rel} is a Git LFS pointer")
        assert p.stat().st_size > 0


def test_send_models_uses_same_relative_paths(tmp_path):
    for rel in iro_send.IRO_MODELS:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(rel.encode())
    fake = FakeRemote()
    results = iro_send.send_models(tmp_path, "~/pi_prithiveen/edgewatch", fake.run, sleep=lambda s: None)
    assert set(fake.files) == {"pi_prithiveen/edgewatch/" + r for r in iro_send.IRO_MODELS}
    assert set(results.values()) == {"sent"}
