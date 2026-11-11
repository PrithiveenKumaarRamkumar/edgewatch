import json, sys, urllib.request, urllib.parse, time
UA = {"User-Agent": "research-client/1.0"}
def rows(ds, split, offset, length=100, config="default"):
    url = ("https://datasets-server.huggingface.co/rows?dataset=" + urllib.parse.quote(ds, safe="") +
           f"&config={config}&split={split}&offset={offset}&length={length}")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            err = str(e); time.sleep(3)
    return {"__error__": err}
if __name__ == "__main__":
    ds, split, offset, length = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    cfg = sys.argv[5] if len(sys.argv) > 5 else "default"
    d = rows(ds, split, offset, length, cfg)
    if "__error__" in d:
        print("ERROR", d["__error__"]); sys.exit(1)
    print("num_rows_total:", d.get("num_rows_total"), "features:", [f["name"] for f in d.get("features", [])])
    for r in d["rows"]:
        row = r["row"]
        out = {}
        for k, v in row.items():
            if k == "pixels" and isinstance(v, str):
                out[k] = " ".join(v.split()[:8]) + " ..."
            elif isinstance(v, dict) and "src" in v:
                out[k] = "<img %sx%s>" % (v.get("width"), v.get("height"))
            else:
                out[k] = v
        print(r["row_idx"], out)
