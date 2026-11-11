# Minimal parquet page walker (thrift compact PageHeader) + pure-python snappy, to pull the first PNGs.
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def varint(b, p):
    r = s = 0
    while True:
        x = b[p]; p += 1
        r |= (x & 0x7f) << s
        if x < 0x80: return r, p
        s += 7
def zz(n): return (n >> 1) ^ -(n & 1)
def read_struct(b, p):
    fields = {}; last = 0
    while True:
        h = b[p]; p += 1
        if h == 0: return fields, p
        t = h & 0x0f; d = h >> 4
        if d == 0:
            v, p = varint(b, p); fid = zz(v)
        else:
            fid = last + d
        last = fid
        if t in (1, 2): fields[fid] = (t == 1)
        elif t == 3: fields[fid] = b[p]; p += 1
        elif t in (4, 5, 6): v, p = varint(b, p); fields[fid] = zz(v)
        elif t == 7: p += 8
        elif t == 8: n, p = varint(b, p); fields[fid] = b[p:p+n]; p += n
        elif t == 12: fields[fid], p = read_struct(b, p)
        elif t == 9:
            sh = b[p]; p += 1; n = sh >> 4; et = sh & 0x0f
            if n == 15: n, p = varint(b, p)
            lst = []
            for _ in range(n):
                if et == 12: v, p = read_struct(b, p)
                elif et in (5, 6, 4): v, p = varint(b, p); v = zz(v)
                elif et == 8: m, p = varint(b, p); v = b[p:p+m]; p += m
                else: raise ValueError("list type %d" % et)
                lst.append(v)
            fields[fid] = lst
        else: raise ValueError("type %d" % t)
def snappy(buf):
    n, p = varint(buf, 0); out = bytearray()
    while p < len(buf):
        tag = buf[p]; p += 1; t = tag & 3
        if t == 0:
            ln = tag >> 2
            if ln < 60: ln += 1
            else:
                nb = ln - 59; ln = int.from_bytes(buf[p:p+nb], "little") + 1; p += nb
            out += buf[p:p+ln]; p += ln
        else:
            if t == 1: ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | buf[p]; p += 1
            elif t == 2: ln = (tag >> 2) + 1; off = int.from_bytes(buf[p:p+2], "little"); p += 2
            else: ln = (tag >> 2) + 1; off = int.from_bytes(buf[p:p+4], "little"); p += 4
            for _ in range(ln): out.append(out[-off])
    assert len(out) == n, (len(out), n)
    return bytes(out)
def pngs_from(path, want=3):
    b = open(path, "rb").read()
    p = 4; found = []
    while p < len(b) - 64 and len(found) < want:
        hdr, q = read_struct(b, p)
        if not (1 in hdr and 2 in hdr and 3 in hdr and isinstance(hdr[1], int)):
            p = q; continue   # inline ColumnMetaData copy written after a column chunk
        csize = hdr[3]; usize = hdr[2]; ptype = hdr[1]
        body = b[q:q+csize]
        if len(body) < csize:
            print("  page truncated by range read; type", ptype, "csize", csize); break
        raw = snappy(body)
        sig = b"\x89PNG\r\n\x1a\n"
        i = raw.find(sig)
        print(f"  page type={ptype} csize={csize} usize={usize} pngs_in_page={raw.count(sig)}")
        while i != -1 and len(found) < want:
            j = raw.find(b"IEND", i); found.append(raw[i:j+8]); i = raw.find(sig, j)
        p = q + csize
    return found
if __name__ == "__main__":
    from PIL import Image
    import numpy as np
    from rows import rows
    path, refsplit = sys.argv[1], sys.argv[2]
    found = pngs_from(path)
    ref = rows("chitradrishti/fer2013", refsplit, 0, len(found))["rows"]
    for k, (pb, r) in enumerate(zip(found, ref)):
        im = Image.open(io.BytesIO(pb)); a3 = np.asarray(im)
        same_ch = bool((a3[..., 0] == a3[..., 1]).all() and (a3[..., 0] == a3[..., 2]).all()) if a3.ndim == 3 else True
        a = a3[..., 0] if a3.ndim == 3 else a3
        print("    channels equal (gray stored as RGB):", same_ch)
        refpix = np.array([int(x) for x in r["row"]["pixels"].split()], dtype=np.uint8).reshape(48, 48)
        print(f"  png {k}: mode={im.mode} size={im.size} vs CSV row {r['row']['Unnamed: 0']}: identical={a.shape == refpix.shape and bool((a == refpix).all())}")
