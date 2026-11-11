"""Inspect a remote wheel (zip) with HTTP Range requests, without downloading the whole file.

usage: remote_zip.py URL [member-substring-to-grep:pattern ...] [--list]
Prints total bytes fetched so the download stays small.
"""
import io
import re
import sys
import urllib.request
import zipfile

UA = "range-inspect/0.1"


class RangeFile(io.RawIOBase):
    def __init__(self, url, block=256 * 1024):
        self.url = url
        self.pos = 0
        self.block = block
        self.cache = {}
        self.fetched = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
            self.final_url = r.geturl()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def _get_block(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        start = idx * self.block
        end = min(self.size, start + self.block) - 1
        req = urllib.request.Request(self.final_url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if len(data) != end - start + 1:
            raise IOError(f"range request returned {len(data)} bytes, expected {end-start+1} (server ignored Range?)")
        self.fetched += len(data)
        self.cache[idx] = data
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            idx = self.pos // self.block
            blk = self._get_block(idx)
            off = self.pos - idx * self.block
            chunk = blk[off : off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main():
    url = sys.argv[1]
    args = sys.argv[2:]
    rf = RangeFile(url)
    print(f"wheel size: {rf.size/1e6:.1f} MB")
    zf = zipfile.ZipFile(rf)
    infos = zf.infolist()
    print(f"members: {len(infos)}")
    if "--list" in args:
        for i in infos:
            print(f"   {i.file_size:>12}  {i.filename}")
    for a in args:
        if a.startswith("--"):
            continue
        member, pat = a.split(":", 1)
        names = [i.filename for i in infos if i.filename == member]
        if not names:
            print(f"[{member}] not found")
            continue
        text = zf.read(names[0]).decode("utf-8", "replace")
        hits = [ln.strip() for ln in text.splitlines() if re.search(pat, ln)]
        print(f"[{member}] {len(text)} chars; lines matching /{pat}/: {len(hits)}")
        for h in hits[:15]:
            print("     ", h[:160])
    print(f"bytes fetched: {rf.fetched/1e3:.0f} kB")


if __name__ == "__main__":
    main()
