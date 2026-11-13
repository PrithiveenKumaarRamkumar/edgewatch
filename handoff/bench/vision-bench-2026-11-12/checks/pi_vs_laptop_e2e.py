"""IRO's end-to-end rows against the laptop's: throughput (fps, stage p50s, CPU) and real time (CPU %, skipped
frames, the person check), with each IRO loop's clock, temperature and throttle state. From the repo root:

    python handoff/bench/vision-bench-2026-11-12/checks/pi_vs_laptop_e2e.py         handoff/bench/vision-bench-2026-11-12/pi-2026-11-13/vision_results.json > e2e_compare.md
"""
import json, sys
from pathlib import Path
P = json.load(open(sys.argv[1], encoding="utf-8"))
L = json.load(open("handoff/bench/vision-bench-2026-11-12/vision_results.json", encoding="utf-8"))
RT = json.load(open("handoff/bench/vision-bench-2026-11-12/realtime-laptop/vision_results.json", encoding="utf-8"))

def key(r):
    rt = bool(r.get("realtime"))   # throughput rows run each config's own OpenCV threads (the laptop's main run predates the field)
    return (Path(r["config"].replace("\\", "/")).name, Path(r["clip"].replace("\\", "/")).name, r.get("max_side"),
            rt, r.get("opencv_threads") if rt else None, r.get("person"))

lap = {key(r): r for r in L["e2e"]["runs"] + RT["e2e"]["runs"]}
def p50(d):
    if isinstance(d, dict):
        return d.get("p50")
    if isinstance(d, list) and d:
        return sorted(d)[len(d) // 2]
    return None
def calls(d):
    return d.get("n") if isinstance(d, dict) else (len(d) if isinstance(d, list) else 0)
def f(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"

pr = P["e2e"]["runs"]
print("Throughput rows (as fast as each pipeline can go):")
print("| Config | Clip | Side | Person | IRO fps | Laptop fps | IRO det p50 | IRO emo p50 | IRO CPU % | ARM MHz | °C | Flags |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in pr:
    if r.get("realtime"):
        continue
    l = lap.get(key(r), {})
    lp = r.get("loop") or {}
    arm = lp.get("arm_mhz") or [None, None]
    print(f"| {key(r)[0]} | {key(r)[1][:9]} | {r.get('max_side') or 'native'} | {r.get('person') or '–'} | {f(r.get('fps'))} | {f(l.get('fps'))} | "
          f"{f(p50(r.get('detector_ms')))} | {f(p50(r.get('emotion_ms')))} | {f(r.get('cpu_pct_mean'),0)} | {arm[0]}→{arm[1]} | {f(lp.get('temp_c'))} | {(lp.get('throttled') or '?')[-4:]} |" + (f" ERROR {r.get('error')}" if r.get("error") else ""))
print("\nReal-time rows (each clip at 30 fps; frames the pipeline is late for are skipped):")
print("| Config | Clip | OpenCV thr | Person check | IRO CPU % | Laptop CPU % | IRO skipped | Laptop skipped | IRO det p50 | IRO person p50 | person calls | ARM MHz | °C | Flags |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in pr:
    if not r.get("realtime"):
        continue
    l = lap.get(key(r), {})
    lp = r.get("loop") or {}
    arm = lp.get("arm_mhz") or [None, None]
    pm = r.get("person_ms")
    print(f"| {key(r)[0]} | {key(r)[1][:9]} | {r.get('opencv_threads')} | {(r.get('person') or '–') + (f" ({r.get('person_threads')}t)" if r.get('person') else '')} | "
          f"{f(r.get('cpu_pct_mean'),0)} | {f(l.get('cpu_pct_mean'),0)} | {r.get('dropped')}/{r.get('frames')} | "
          f"{(str(l.get('dropped')) + '/' + str(l.get('frames'))) if l else '–'} | {f(p50(r.get('detector_ms')))} | {f(p50(pm))} | "
          f"{calls(pm)} | {arm[0]}→{arm[1]} | {f(lp.get('temp_c'))} | {(lp.get('throttled') or '?')[-4:]} |" + (f" ERROR {r.get('error')}" if r.get("error") else ""))
