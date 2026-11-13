"""Data preparation for the vision benchmark: FER2013 (original labels) joined row by row with the FER+
relabelling, in one npz that needs numpy alone to read."""
from __future__ import annotations

import csv
import hashlib
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from edgewatch.emotion.catalog import ModelFile, verify
from edgewatch.emotion.classifier import EMOTIONS
from edgewatch.models import download

FER_URL = "https://huggingface.co/datasets/DerrickUnleashed/FER-2013/resolve/main/fer2013.tar.gz"
FER_SIZE = 96_433_867
FER_MEMBER = "fer2013/fer2013.csv"
FER_CSV_MD5 = "f8428a1edbd21e88f42c73edd2a14f95"
FERPLUS_URL = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"
FERPLUS_SIZE = 1_602_762
FER_SPLITS = ("Training", "PublicTest", "PrivateTest")


def read_fer2013_csv(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pixels uint8 (N,48,48), labels int8 (N,) in EMOTIONS order, usage str (N,)."""
    pixels, labels, usage = [], [], []
    with open(path, newline="") as f:
        if f.readline().strip() != "emotion,pixels,Usage":
            raise ValueError(f"{path}: unexpected header, expected 'emotion,pixels,Usage'")
        for line in f:
            line = line.strip()
            if not line:
                continue
            emotion, pix, use = line.split(",")
            pixels.append(np.array(pix.split(), dtype=np.uint8).reshape(48, 48))
            labels.append(int(emotion))
            usage.append(use)
    if not pixels:
        raise ValueError(f"{path}: no rows")
    labels = np.array(labels, dtype=np.int8)
    if labels.min() < 0 or labels.max() >= len(EMOTIONS):
        raise ValueError(f"{path}: label outside 0..{len(EMOTIONS) - 1}")
    return np.stack(pixels), labels, np.array(usage, dtype=str)


def read_ferplus_csv(path) -> tuple[np.ndarray, np.ndarray]:
    """usage (N,) and votes float32 (N,10): neutral..contempt, unknown, NF. Image names are ignored (they
    are missing or duplicated in places), so rows are only ever matched by position."""
    usage, votes = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["Usage", "Image name"] or len(header) != 12:
            raise ValueError(f"{path}: unexpected header {header}")
        for row in reader:
            if not row:
                continue
            usage.append(row[0])
            votes.append([float(x) for x in row[2:12]])
    return np.array(usage, dtype=str), np.array(votes, dtype=np.float32)


def ferplus_majority(votes: np.ndarray) -> np.ndarray:
    """FERPlus `_process_data` in majority mode: index into FERPLUS_LABELS, or -1 for a dropped row."""
    v = votes.astype(np.float64).copy()
    v[v < 1.0 + 1e-9] = 0.0                                           # drop single votes
    total, top, peak = v.sum(1), v.argmax(1), v.max(1)
    label = np.where(peak > 0.5 * total, top, 8)                      # 8 = unknown
    return np.where(label < 8, label, -1).astype(np.int8)             # unknown (8) and NF (9) dropped


def align_rows(fer_usage: np.ndarray, ferplus_usage: np.ndarray) -> None:
    if len(fer_usage) != len(ferplus_usage):
        raise ValueError(f"FER2013 has {len(fer_usage)} rows but FER+ has {len(ferplus_usage)}: length mismatch")
    diff = np.flatnonzero(fer_usage != ferplus_usage)
    if len(diff):
        i = int(diff[0])
        raise ValueError(f"FER2013 and FER+ differ at row {i}: usage {fer_usage[i]!r} vs {ferplus_usage[i]!r}")


def _extract_member(tar_path: Path, dest: Path) -> str:
    """Stream FER_MEMBER out of the tar (never extractall); returns the MD5 of what was written."""
    md5 = hashlib.md5()
    with tarfile.open(tar_path, "r:gz") as tf:
        src = tf.extractfile(FER_MEMBER)
        if src is None:
            raise ValueError(f"{tar_path}: {FER_MEMBER} is not a file")
        with src, open(dest, "wb") as out:
            while chunk := src.read(1 << 20):
                md5.update(chunk)
                out.write(chunk)
    return md5.hexdigest()


def prepare_fer(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    raw = data_dir / "raw"
    tar_path = download(FER_URL, raw / "fer2013.tar.gz", expected_size=FER_SIZE)
    plus_path = download(FERPLUS_URL, raw / "fer2013new.csv", expected_size=FERPLUS_SIZE)
    csv_path = raw / "fer2013.csv"
    got = _extract_member(tar_path, csv_path)
    if got != FER_CSV_MD5:
        csv_path.unlink(missing_ok=True)
        raise ValueError(f"{FER_MEMBER} MD5 {got} != expected {FER_CSV_MD5}: the upstream file changed")
    pixels, fer_label, usage = read_fer2013_csv(csv_path)
    plus_usage, votes = read_ferplus_csv(plus_path)
    align_rows(usage, plus_usage)
    ferplus_label = ferplus_majority(votes)
    out = data_dir / "fer2013.npz"
    np.savez(out, pixels=pixels, fer_label=fer_label, usage=usage, ferplus_label=ferplus_label)
    for split in FER_SPLITS:
        print(f"{split} {int((usage == split).sum())}")
    kept = int(((usage == "PrivateTest") & (ferplus_label >= 0)).sum())
    print(f"FER+ keeps {kept} PrivateTest rows (MD5 {got} ok); wrote {out}")
    return out


@dataclass
class FerData:
    pixels: np.ndarray         # uint8 (N,48,48)
    fer_label: np.ndarray      # int8, index into EMOTIONS
    usage: np.ndarray          # str
    ferplus_label: np.ndarray  # int8, index into FERPLUS_LABELS, -1 = dropped

    def rows(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.usage == split)


def load_fer(npz) -> FerData:
    with np.load(npz) as z:
        return FerData(z["pixels"], z["fer_label"], z["usage"], z["ferplus_label"])


# ---------------------------------------------------------------- WIDER FACE validation

_WIDER_BASE = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/"
WIDER_VAL_URL = _WIDER_BASE + "WIDER_val.zip"
WIDER_SPLIT_URL = _WIDER_BASE + "wider_face_split.zip"
WIDER_VAL_FILE = ModelFile("WIDER_val.zip", (WIDER_VAL_URL,), 362_752_168,
                           "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a")
WIDER_SPLIT_FILE = ModelFile("wider_face_split.zip", (WIDER_SPLIT_URL,), 3_591_642,
                             "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c")
WIDER_GT_MEMBER = "wider_face_split/wider_face_val_bbx_gt.txt"
WIDER_IMAGES_PREFIX = "WIDER_val/images/"


def _fetch_wider_zip(url: str, dest: Path, f: ModelFile) -> Path:
    """The zip at dest, downloaded if needed; a wrong size or digest deletes it and raises."""
    download(url, dest, expected_size=f.size)
    verify(dest, f)
    return dest


def _extract_wider(zip_path: Path, wanted, target: Path) -> int:
    """Extract the members `wanted` accepts, none of which may land outside `target`."""
    target = Path(target).resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not m.is_dir() and wanted(m.filename)]
        for m in members:
            dest = (target / m.filename).resolve()
            if not dest.is_relative_to(target):
                raise ValueError(f"{zip_path.name}: member {m.filename!r} resolves outside {target}")
        for m in members:
            dest = target / m.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dest, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
    return len(members)


def prepare_wider(data_dir: Path) -> Path:
    """data_dir/wider/ with WIDER_val/images/... and wider_face_split/wider_face_val_bbx_gt.txt."""
    root = Path(data_dir) / "wider"
    raw = root / "raw"
    val = _fetch_wider_zip(WIDER_VAL_URL, raw / WIDER_VAL_FILE.name, WIDER_VAL_FILE)
    split = _fetch_wider_zip(WIDER_SPLIT_URL, raw / WIDER_SPLIT_FILE.name, WIDER_SPLIT_FILE)
    _extract_wider(split, lambda n: n == WIDER_GT_MEMBER, root)
    n = _extract_wider(val, lambda n: n.startswith(WIDER_IMAGES_PREFIX), root)
    print(f"WIDER val: {n} images extracted to {root}")
    return root


WIDER_ATTRS = ("blur", "expression", "illumination", "invalid", "occlusion", "pose")   # ground-truth columns 4-9


@dataclass
class WiderImage:
    path: str               # relative to WIDER_val/images
    boxes: np.ndarray       # (k,4) x, y, w, h in image pixels
    invalid: np.ndarray     # (k,) bool
    attrs: np.ndarray | None = None     # (k,6) each face's WIDER_ATTRS


def read_wider_gt(path) -> list[WiderImage]:
    lines = Path(path).read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        name, count = lines[i].strip(), int(lines[i + 1])
        i += 2
        rows = lines[i:i + max(count, 1)]       # a zero-face image still has one all-zero line
        i += max(count, 1)
        a = np.array([[float(x) for x in r.split()] for r in rows[:count]], dtype=np.float64).reshape(-1, 10)
        out.append(WiderImage(name, a[:, :4], a[:, 7] > 0, a[:, 4:10]))
    return out


# ---------------------------------------------------------------- end-to-end clip and speed inputs

def make_clip_640x480(src: Path, dst: Path) -> Path:
    """Centre-crop `src` to 4:3, resize to 640x480, keep the fps, write mp4v: IRO's camera frame."""
    import cv2

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (640, 480))
    if not writer.isOpened():  # no mp4v encoder in this OpenCV build: say so instead of writing nothing
        cap.release()
        raise RuntimeError(f"cannot write {dst}: this OpenCV build opened no mp4v writer")
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            h, w = img.shape[:2]
            if w * 3 > h * 4:                         # wider than 4:3: cut the sides
                cw = h * 4 // 3
                x = (w - cw) // 2
                img = img[:, x:x + cw]
            elif w * 3 < h * 4:                       # taller than 4:3: cut top and bottom
                ch = w * 3 // 4
                y = (h - ch) // 2
                img = img[y:y + ch]
            writer.write(cv2.resize(img, (640, 480), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
        writer.release()
    return dst


def speed_inputs(clip: Path, out_dir: Path) -> tuple[Path, Path]:
    """Two .npy files for the speed benchmark: frame 30 of the clip, and the largest YuNet face in it
    resized to 96x96 (the frame's centre 160x160 when YuNet finds nothing)."""
    import cv2

    from edgewatch.config import find_root
    from edgewatch.emotion.faces import make_detector

    cap = cv2.VideoCapture(str(clip))
    frame = None
    try:
        for _ in range(31):                           # frame 30, or the last one of a shorter clip
            ok, img = cap.read()
            if not ok:
                break
            frame = img
    finally:
        cap.release()
    if frame is None:
        raise ValueError(f"{clip}: no frames")
    faces = make_detector({"detector": "yunet", "detect_max_side": 640}, find_root() / "models" / "emotion").detect(frame)
    h, w = frame.shape[:2]
    if faces:
        x, y, bw, bh = max(faces, key=lambda f: f.box[2] * f.box[3]).box
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
        crop = frame[y0:y1, x0:x1]
    else:
        crop = frame[h // 2 - 80:h // 2 + 80, w // 2 - 80:w // 2 + 80]
    crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
    out_dir.mkdir(parents=True, exist_ok=True)
    a, b = out_dir / "frame.npy", out_dir / "face.npy"
    np.save(a, frame)
    np.save(b, crop)
    return a, b
