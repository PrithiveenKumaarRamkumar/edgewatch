import hashlib
import io
import shutil
import tarfile

import numpy as np
import pytest

from edgewatch.bench import vision_data as vd


def _pix(v):
    return " ".join([str(v)] * 2304)


def _fer_csv(rows):
    return "emotion,pixels,Usage\n" + "".join(f"{e},{_pix(p)},{u}\n" for e, p, u in rows)


FERPLUS_HEADER = "Usage,Image name,neutral,happiness,surprise,sadness,anger,disgust,fear,contempt,unknown,NF\n"


def test_read_fer2013_csv_parses_pixels_labels_and_usage(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text(_fer_csv([(0, 0, "Training"), (6, 255, "PublicTest"), (3, 7, "PrivateTest")]))
    pixels, labels, usage = vd.read_fer2013_csv(p)
    assert pixels.shape == (3, 48, 48) and pixels.dtype == np.uint8
    assert pixels[1].min() == 255 and pixels[2].max() == 7
    assert labels.dtype == np.int8 and labels.tolist() == [0, 6, 3]
    assert usage.tolist() == ["Training", "PublicTest", "PrivateTest"]


@pytest.mark.parametrize("votes,label", [
    ([6, 2, 2, 0, 0, 0, 0, 0, 0, 0], 0),
    ([5, 5, 0, 0, 0, 0, 0, 0, 0, 0], -1),
    ([3, 1, 1, 1, 1, 1, 1, 1, 0, 0], 0),
    ([0] * 9 + [10], -1),
    ([0] * 8 + [10, 0], -1),
    ([0] * 10, -1),
    ([0, 0, 0, 0, 0, 0, 0, 6, 2, 2], 7),
])
def test_ferplus_majority_follows_the_ferplus_repo(votes, label):
    out = vd.ferplus_majority(np.array([votes], dtype=np.float32))
    assert out.dtype == np.int8 and out.tolist() == [label]


def test_align_rows_refuses_shifted_files():
    a = np.array(["Training", "Training", "PublicTest"])
    b = np.array(["Training", "Training", "PrivateTest"])
    vd.align_rows(a, a.copy())
    with pytest.raises(ValueError, match="row 2"):
        vd.align_rows(a, b)
    with pytest.raises(ValueError, match="length"):
        vd.align_rows(a, b[:2])


def test_prepare_fer_end_to_end_on_tiny_files(tmp_path, monkeypatch, capsys):
    rows = [(0, 10, "Training"), (3, 20, "PublicTest"), (4, 30, "PrivateTest"), (6, 40, "PrivateTest")]
    csv_bytes = _fer_csv(rows).encode()
    src = tmp_path / "src"
    src.mkdir()
    tar_path = src / "fer2013.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo(vd.FER_MEMBER)
        info.size = len(csv_bytes)
        tf.addfile(info, io.BytesIO(csv_bytes))
    plus_path = src / "fer2013new.csv"
    plus_path.write_text(
        FERPLUS_HEADER
        + "Training,a.png,8,2,0,0,0,0,0,0,0,0\n"
        + "PublicTest,b.png,0,9,1,0,0,0,0,0,0,0\n"
        + "PrivateTest,,0,0,0,7,3,0,0,0,0,0\n"          # unnamed row still aligns
        + "PrivateTest,d.png,0,0,0,0,0,0,0,0,0,10\n")   # NF: dropped
    monkeypatch.setattr(vd, "FER_CSV_MD5", hashlib.md5(csv_bytes).hexdigest())

    def fake_download(url, dest, expected_size=None, quiet=False, **kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tar_path if url == vd.FER_URL else plus_path, dest)
        return dest

    monkeypatch.setattr(vd, "download", fake_download)
    out = vd.prepare_fer(tmp_path / "data")
    assert out == tmp_path / "data" / "fer2013.npz"
    with np.load(out) as z:  # no allow_pickle: plain arrays only
        assert sorted(z.files) == ["fer_label", "ferplus_label", "pixels", "usage"]
        assert z["pixels"].shape == (4, 48, 48) and z["pixels"][:, 0, 0].tolist() == [10, 20, 30, 40]
        assert z["fer_label"].tolist() == [0, 3, 4, 6]
        assert z["usage"].tolist() == ["Training", "PublicTest", "PrivateTest", "PrivateTest"]
        assert z["ferplus_label"].tolist() == [0, 1, 3, -1]
    printed = capsys.readouterr().out
    assert "PrivateTest 2" in printed and "FER+ keeps 1 PrivateTest" in printed
    data = vd.load_fer(out)
    assert data.rows("PrivateTest").tolist() == [2, 3]


def test_prepare_fer_rejects_a_changed_csv(tmp_path, monkeypatch):
    csv_bytes = _fer_csv([(0, 1, "Training")]).encode()
    tar_path = tmp_path / "t.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo(vd.FER_MEMBER)
        info.size = len(csv_bytes)
        tf.addfile(info, io.BytesIO(csv_bytes))
    monkeypatch.setattr(vd, "download", lambda url, dest, *a, **k: (dest.parent.mkdir(parents=True, exist_ok=True), shutil.copy(tar_path, dest), dest)[2])
    with pytest.raises(ValueError, match="MD5"):
        vd.prepare_fer(tmp_path / "d")


WIDER_GT = (
    "0--Parade/a.jpg\n0\n0 0 0 0 0 0 0 0 0 0\n"
    "0--Parade/b.jpg\n2\n10 20 30 40 0 0 0 0 0 0\n5 6 7 8 1 0 0 1 0 0\n"
)


def test_read_wider_gt_handles_an_image_with_no_faces(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(WIDER_GT)
    imgs = vd.read_wider_gt(p)
    assert [i.path for i in imgs] == ["0--Parade/a.jpg", "0--Parade/b.jpg"]
    assert imgs[0].boxes.shape == (0, 4) and imgs[0].invalid.shape == (0,)
    assert imgs[1].boxes.tolist() == [[10, 20, 30, 40], [5, 6, 7, 8]]
    assert imgs[1].invalid.tolist() == [False, True]


def test_read_wider_gt_keeps_each_faces_attributes(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text(WIDER_GT)
    imgs = vd.read_wider_gt(p)
    assert vd.WIDER_ATTRS == ("blur", "expression", "illumination", "invalid", "occlusion", "pose")
    assert imgs[0].attrs.shape == (0, 6)
    assert imgs[1].attrs.tolist() == [[0, 0, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0]]


def test_prepare_wider_refuses_members_outside_the_folder(tmp_path, monkeypatch):
    import zipfile

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("WIDER_val/images/../../../evil.txt", "x")
    ok = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok, "w") as z:
        z.writestr("wider_face_split/wider_face_val_bbx_gt.txt", WIDER_GT)
    monkeypatch.setattr(vd, "_fetch_wider_zip", lambda url, dest, f: {vd.WIDER_VAL_URL: bad, vd.WIDER_SPLIT_URL: ok}[url])
    with pytest.raises(ValueError, match="outside"):
        vd.prepare_wider(tmp_path / "d")
    # extracted into d/wider, the member's three ".." would have reached d/evil.txt
    assert not (tmp_path / "d" / "evil.txt").exists() and not list(tmp_path.rglob("evil.txt"))


def test_prepare_wider_extracts_only_wanted_members(tmp_path, monkeypatch):
    import zipfile

    val = tmp_path / "v.zip"
    with zipfile.ZipFile(val, "w") as z:
        z.writestr("WIDER_val/images/0--Parade/a.jpg", b"img")
        z.writestr("WIDER_val/readme.txt", "no")
    split = tmp_path / "s.zip"
    with zipfile.ZipFile(split, "w") as z:
        z.writestr("wider_face_split/wider_face_val_bbx_gt.txt", WIDER_GT)
        z.writestr("wider_face_split/other.txt", "no")
    monkeypatch.setattr(vd, "_fetch_wider_zip", lambda url, dest, f: {vd.WIDER_VAL_URL: val, vd.WIDER_SPLIT_URL: split}[url])
    out = vd.prepare_wider(tmp_path / "d")
    assert (out / "WIDER_val/images/0--Parade/a.jpg").read_bytes() == b"img"
    assert (out / "wider_face_split/wider_face_val_bbx_gt.txt").exists()
    assert not (out / "WIDER_val/readme.txt").exists()
    assert not (out / "wider_face_split/other.txt").exists()
