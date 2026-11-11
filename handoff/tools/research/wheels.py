"""Summarise PyPI simple-JSON listings: which versions ship Linux aarch64 wheels, for which Python tags."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

WHEEL_RE = re.compile(
    r"^(?P<name>[^-]+)-(?P<ver>[^-]+)(-(?P<build>\d[^-]*))?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)


def vkey(v):
    parts = re.split(r"[.+-]", v)
    out = []
    for p in parts:
        m = re.match(r"^(\d+)(.*)$", p)
        if m:
            out.append((int(m.group(1)), m.group(2)))
        else:
            out.append((-1, p))
    return out


def main(path, show_all=False, only_recent=0):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    files = data["files"]
    by_ver = defaultdict(list)
    all_versions = set(data.get("versions", []))
    for f in files:
        fn = f["filename"]
        m = WHEEL_RE.match(fn)
        if not m:
            continue
        if f.get("yanked"):
            yanked = " (YANKED)"
        else:
            yanked = ""
        by_ver[m.group("ver")].append((m.group("py"), m.group("abi"), m.group("plat"), f.get("size"), f.get("upload-time", "")[:10], yanked, fn))
    vers = sorted(by_ver, key=vkey)
    print(f"package: {data['name']}  total versions listed: {len(all_versions)}  latest(listed): {sorted(all_versions, key=vkey)[-1] if all_versions else '?'}")
    if only_recent:
        vers = vers[-only_recent:]
    for v in vers:
        rows = by_ver[v]
        aarch = [r for r in rows if "aarch64" in r[2] and "linux" in r[2]]
        tags = sorted({f"{r[0]}-{r[1]}" for r in aarch})
        plats = sorted({r[2] for r in aarch})
        date = min(r[4] for r in rows)
        allpy = sorted({r[0] for r in rows})
        if aarch or show_all:
            print(f"  {v:<14} {date}  linux-aarch64 tags: {', '.join(tags) or '-'}  plats: {', '.join(plats) or '-'}  (all py tags: {','.join(allpy)})")
            for r in aarch:
                if r[0] in ("cp311", "cp313", "cp37", "cp38", "cp39", "cp310", "cp312", "cp314") or r[1] in ("abi3", "none"):
                    pass
    return by_ver


if __name__ == "__main__":
    p = sys.argv[1]
    show_all = "--all" in sys.argv
    recent = 0
    for a in sys.argv:
        if a.startswith("--recent="):
            recent = int(a.split("=")[1])
    main(p, show_all, recent)
