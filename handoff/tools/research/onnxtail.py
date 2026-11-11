import sys
def varint(b, p):
    r = s = 0
    while True:
        x = b[p]; p += 1
        r |= (x & 0x7f) << s
        if x < 0x80: return r, p
        s += 7
def parse_msg(b, p, end):
    out = []
    while p < end:
        key, p = varint(b, p); fn, wt = key >> 3, key & 7
        if wt == 0: v, p = varint(b, p); out.append((fn, v))
        elif wt == 2:
            n, p = varint(b, p)
            if p + n > end: raise ValueError
            out.append((fn, (p, p + n))); p += n
        elif wt == 1: p += 8
        elif wt == 5: p += 4
        else: raise ValueError
    if p != end: raise ValueError
    return out
def dims_of(b, rng):
    # TypeProto -> tensor_type(1) -> elem_type(1), shape(2) -> dim(1) -> dim_value(1)/dim_param(2)
    t = dict((k, v) for k, v in parse_msg(b, *rng))
    tt = parse_msg(b, *t[1])
    elem = [v for k, v in tt if k == 1]
    shape = [v for k, v in tt if k == 2]
    dims = []
    if shape:
        for k, v in parse_msg(b, *shape[0]):
            if k == 1:
                d = parse_msg(b, *v)
                for kk, vv in d:
                    dims.append(vv if kk == 1 else b[vv[0]:vv[1]].decode("latin-1"))
    return elem, dims
for path in sys.argv[1:]:
    b = open(path, "rb").read()
    seen = set()
    for i in range(len(b) - 2):
        if b[i] in (0x5a, 0x62):
            try:
                n, p = varint(b, i + 1)
                if n < 4 or n > 300 or p + n > len(b): continue
                fields = parse_msg(b, p, p + n)
                name = [b[v[0]:v[1]].decode("ascii") for k, v in fields if k == 1 and isinstance(v, tuple)]
                typ = [v for k, v in fields if k == 2 and isinstance(v, tuple)]
                if name and typ:
                    elem, dims = dims_of(b, typ[0])
                    key = (b[i], name[0])
                    if key not in seen:
                        seen.add(key)
                        print(path.split("\\")[-1].split("/")[-1], "input" if b[i] == 0x5a else "output", name[0], "elem_type", elem, "dims", dims)
            except Exception:
                pass
