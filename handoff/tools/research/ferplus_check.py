import collections, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rows import rows
path = sys.argv[1]
raw = open(path, "rb").read()
print("CRLF lines:", raw.count(b"\r\n"), "LF:", raw.count(b"\n"))
rd = list(csv.reader(open(path, newline="", encoding="utf-8")))
hdr, body = rd[0], rd[1:]
print("header:", hdr)
print("rows:", len(body))
print("first rows:", body[:3])
cnt = collections.Counter(r[0] for r in body)
print("usage counts:", dict(cnt))
trans = [i for i in range(1, len(body)) if body[i][0] != body[i-1][0]]
print("usage transitions at row indices:", trans)
empty = [i for i, r in enumerate(body) if not r[1].strip()]
print("rows with empty Image name:", len(empty), "by usage:", dict(collections.Counter(body[i][0] for i in empty)))
bad = [i for i, r in enumerate(body) if r[1].strip() and r[1].strip() != "fer%07d.png" % i]
print("image names not equal to fer%07d.png of row index:", len(bad))
names = hdr[2:12]
emo_to_fer = {"neutral": 6, "happiness": 3, "surprise": 5, "sadness": 4, "anger": 0, "disgust": 1, "fear": 2}
def majority(r):
    v = [int(x) for x in r[2:12]]
    m = max(v[:8]); idx = v.index(m)
    return emo_to_fer.get(names[idx].strip().lower())
ref = {"train": (0, ["train"]), "test": (28709, None), "validation": (32298, None)}
for split, base, offs in (("train", 0, (0, 14354, 28609)), ("test", 28709, (0, 1794, 3489)), ("validation", 32298, (0, 1794, 3489))):
    for off in offs:
        labs = [r["row"]["emotion"] for r in rows("chitradrishti/fer2013", split, off, 100)["rows"]]
        g = base + off
        agree = sum(1 for k, l in enumerate(labs) if majority(body[g + k]) == l)
        agree_shift = sum(1 for k, l in enumerate(labs) if majority(body[g + k + 1]) == l)
        print(f"FER2013 rows {g}..{g+99} ({body[g][0]}): FER+ majority agrees {agree}/100; shifted by one row: {agree_shift}/100")
