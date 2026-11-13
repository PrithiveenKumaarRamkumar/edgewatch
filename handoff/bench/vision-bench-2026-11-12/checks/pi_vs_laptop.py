"""IRO's Pi 5 against the laptop, row by row: the speed phase (p50 ms per call), the doc's Pi estimate band, and
each Pi loop's clock, temperature and throttle state. From the repo root, with the edgewatch venv's Python:

    python handoff/bench/vision-bench-2026-11-12/checks/pi_vs_laptop.py         handoff/bench/vision-bench-2026-11-12/pi-2026-11-13/vision_results.json > speed_compare.md
"""
import json, statistics, sys
P = json.load(open(sys.argv[1], encoding="utf-8"))
L = json.load(open("handoff/bench/vision-bench-2026-11-12/vision_results.json", encoding="utf-8"))
C5 = json.load(open("handoff/bench/vision-bench-2026-11-12/c5-int8-stem-float/vision_results.json", encoding="utf-8"))

def runs(res, group, key):
    try:
        return res["speed"][group][key]["runs"]
    except KeyError:
        return []

def match(rs, threads, side):
    for r in rs:
        if r.get("threads") == threads and r.get("max_side") == side:
            return r
    return None

rows = []
for group in ("classifiers", "detectors", "person"):
    for key in P["speed"][group]:
        lap_runs = runs(C5 if key == "mobilenetv3_small_int8" else L, group, key)
        for pr in runs(P, group, key):
            lr = match(lap_runs, pr.get("threads"), pr.get("max_side"))
            pl, ll = pr.get("latency") or {}, (lr or {}).get("latency") or {}
            loop = pr.get("loop") or {}
            arm = loop.get("arm_mhz") or [None, None]
            est = (lr or {}).get("pi") or {}
            rows.append(dict(group=group, key=key, side=pr.get("max_side"), threads=pr.get("threads"),
                             pi=pl.get("p50_ms"), lap=ll.get("p50_ms"), est=est.get("ms"), lo=est.get("low"), hi=est.get("high"),
                             n=pl.get("n"), arm0=arm[0], arm1=arm[1], temp=loop.get("temp_c"),
                             thr=loop.get("throttled"), own=loop.get("own_cpu_pct"), other=loop.get("other_cpu_pct"),
                             rss=pr.get("rss_peak_mb"), lrss=(lr or {}).get("rss_peak_mb"), err=pr.get("error")))

def fmt(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"

print("| Group | Model | Side | Thr | Laptop p50 | Pi estimate (band) | IRO p50 | IRO/laptop | In band | ARM MHz | °C | Flags | RSS MB IRO / laptop |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    ratio = r["pi"] / r["lap"] if r["pi"] and r["lap"] else None
    inband = "–" if r["lo"] is None or r["pi"] is None else ("yes" if r["lo"] <= r["pi"] <= r["hi"] else ("slower" if r["pi"] > r["hi"] else "faster"))
    thr_now = r["thr"][-4:] if r["thr"] else "?"
    print(f"| {r['group'][:4]} | {r['key']} | {r['side'] or 'native'} | {r['threads'] or 'own'} | {fmt(r['lap'])} | "
          f"{fmt(r['est'])} ({fmt(r['lo'],1)}–{fmt(r['hi'],1)}) | {fmt(r['pi'])} | {fmt(ratio)} | {inband} | "
          f"{r['arm0']}→{r['arm1']} | {fmt(r['temp'],1)} | {thr_now} | {fmt(r['rss'],0)} / {fmt(r['lrss'],0)} |" + (f" ERROR {r['err']}" if r["err"] else ""))

ok = [r for r in rows if r["pi"] and r["lap"]]
full = [r for r in ok if r["arm0"] == 2400 and r["arm1"] == 2400]
thr = [r for r in ok if not (r["arm0"] == 2400 and r["arm1"] == 2400)]
print(f"\nrows {len(rows)}, with both numbers {len(ok)}; at 2400 MHz both ends {len(full)}, slowed at either end {len(thr)}")
for name, subset in (("all", ok), ("2400 MHz", full), ("slowed", thr)):
    for t in (1, 2, 4):
        xs = [r["pi"] / r["lap"] for r in subset if r["threads"] == t]
        if xs:
            print(f"  {name:8s} threads={t}: median IRO/laptop {statistics.median(xs):.2f} over {len(xs)} rows")
inb = [r for r in ok if r["lo"] is not None]
print("in the estimate band:", sum(r["lo"] <= r["pi"] <= r["hi"] for r in inb), "of", len(inb),
      "| slower than band:", sum(r["pi"] > r["hi"] for r in inb), "| faster:", sum(r["pi"] < r["lo"] for r in inb))
temps = [r["temp"] for r in rows if r["temp"] is not None]
print(f"loop temperatures: min {min(temps):.1f}, median {statistics.median(temps):.1f}, max {max(temps):.1f} °C")
