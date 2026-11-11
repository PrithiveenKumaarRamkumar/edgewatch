"""Check ELF PT_LOAD alignment of every .so inside a remote wheel, reading only the start of each member.

A shared object loads on a 16 KiB-page kernel (Raspberry Pi 5 default kernel_2712) only if, for every
PT_LOAD segment, p_offset and p_vaddr are congruent modulo 16384 (p_align >= 16384 guarantees this).

usage: elf_align.py WHEEL_URL [SCRIPTS_DIR]
"""
import os
import struct
import sys
import zipfile
import zlib

sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__)))
from remote_zip import RangeFile  # noqa: E402


def member_head(rf, zf, info, want=16384):
    rf.seek(info.header_offset)
    hdr = rf.read(30)
    sig, _, _, method, _, _, _, csize, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", hdr)
    assert sig == 0x04034B50, "bad local header"
    start = info.header_offset + 30 + nlen + xlen
    rf.seek(start)
    if method == 0:
        return rf.read(want)
    if method != 8:
        raise ValueError(f"compression {method}")
    d = zlib.decompressobj(-15)
    out = b""
    pos = 0
    while len(out) < want and pos < info.compress_size:
        chunk = rf.read(min(65536, info.compress_size - pos))
        pos += len(chunk)
        out += d.decompress(chunk)
    return out


def check(buf):
    if buf[:4] != b"\x7fELF":
        return "not ELF"
    if buf[4] != 2 or buf[5] != 1:
        return "not ELF64 LE"
    e_machine = struct.unpack_from("<H", buf, 0x12)[0]
    e_phoff = struct.unpack_from("<Q", buf, 0x20)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", buf, 0x36)
    loads = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(buf):
            return f"phdrs beyond fetched bytes ({off})"
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", buf, off)
        if p_type == 1:
            loads.append((p_offset, p_vaddr, p_align))
    min_align = min(a for _, _, a in loads)
    ok16k = all((o % 16384) == (v % 16384) for o, v, _ in loads)
    ok64k = all((o % 65536) == (v % 65536) for o, v, _ in loads)
    mach = {183: "aarch64", 62: "x86_64"}.get(e_machine, str(e_machine))
    return f"{mach} PT_LOAD={len(loads)} min_p_align=0x{min_align:x} 16K-congruent={ok16k} 64K-congruent={ok64k}"


def main():
    rf = RangeFile(sys.argv[1], block=64 * 1024)
    zf = zipfile.ZipFile(rf)
    sos = [i for i in zf.infolist() if ".so" in i.filename.rsplit("/", 1)[-1] and not i.filename.endswith("/")]
    print(f"{sys.argv[1].rsplit('/', 1)[-1]}: {len(sos)} shared objects")
    for i in sos:
        try:
            res = check(member_head(rf, zf, i))
        except Exception as e:  # noqa: BLE001
            res = f"error {e}"
        print(f"   {i.file_size/1e6:8.1f} MB  {i.filename}: {res}")
    print(f"   bytes fetched: {rf.fetched/1e6:.1f} MB")


if __name__ == "__main__":
    main()
