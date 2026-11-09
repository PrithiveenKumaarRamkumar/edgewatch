"""Laya for IRO's decider, run by edgewatch's Python (it has ONNX Runtime, tokenizers and edgewatch's
Laya code); the body service stays standard-library only and talks to it over pipes.

  <edgewatch>/.venv/bin/python src/iro/laya_worker.py --model-dir <edgewatch>/models/laya/en

Protocol, one JSON object per line:
  out first  {"ready": true, "model": "laya-en-int8", "load_s": 3.1}   or {"ready": false, "error": "..."}
  in         {"id": 1, "state": "text", "question": {"type": "choice", "instructions": "...", "criteria": {...}}}
  out        {"id": 1, "answer": {"choice": ..., "probabilities": {...}, "confidence": ...}, "ms": 812.4}
             or {"id": 1, "error": "..."}

This file imports nothing from iro, so it runs from a path without installing iro into that venv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, help="Laya checkpoint folder (edgewatch: models/laya/en)")
    ap.add_argument("--precision", default="int8", help="int8 (default) or fp32")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0: all cores)")
    ap.add_argument("--edgewatch-dir", help="an edgewatch checkout, used when edgewatch is not installed in this venv")
    a = ap.parse_args(argv)
    if a.edgewatch_dir and (Path(a.edgewatch_dir) / "src" / "edgewatch").is_dir():
        sys.path.insert(0, str(Path(a.edgewatch_dir) / "src"))
    out = sys.stdout
    try:
        from edgewatch.decision.laya import LayaModel

        model = LayaModel(a.model_dir, precision=a.precision, threads=a.threads or None)
    except Exception as e:  # noqa: BLE001 - reported to the body service, which falls back to reflexes
        out.write(json.dumps({"ready": False, "error": f"{type(e).__name__}: {e}"}) + "\n")
        out.flush()
        return 1
    out.write(json.dumps({"ready": True, "model": model.name, "load_s": round(model.load_s, 2)}) + "\n")
    out.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            t0 = time.perf_counter()
            res = model.predict(req["state"], {"q": req["question"]})
            reply = {"id": rid, "answer": res["answers"]["q"], "ms": round((time.perf_counter() - t0) * 1e3, 1),
                     "tokens": res["usage"]["input_tokens"]}
        except Exception as e:  # noqa: BLE001
            reply = {"id": rid, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()
    model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
