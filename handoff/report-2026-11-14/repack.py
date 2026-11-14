"""Repack an unpacked .docx in the original's entry order and compression, with no folder entries.
Usage: python repack.py <unpacked dir> <original.docx> <out.docx>"""
import sys
import zipfile
from pathlib import Path

src, orig, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
with zipfile.ZipFile(orig) as zo, zipfile.ZipFile(out, "w") as zw:
    names = [i.filename for i in zo.infolist() if not i.filename.endswith("/")]
    on_disk = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
    assert on_disk == set(names), ("entries differ", sorted(on_disk ^ set(names)))
    for info in zo.infolist():
        if info.filename.endswith("/"):
            continue
        zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
        zi.compress_type = info.compress_type
        zi.external_attr = info.external_attr
        zw.writestr(zi, (src / info.filename).read_bytes())
print("wrote", out, "entries:", len(names))
