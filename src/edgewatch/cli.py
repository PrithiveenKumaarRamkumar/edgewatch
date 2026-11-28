"""edgewatch command line."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from .config import Settings, load_yaml


def _settings(args) -> Settings:
    return Settings.load(getattr(args, "config", None), getattr(args, "set", None) or [])


def cmd_run(args) -> int:
    from .api import serve
    from .pipeline import Pipeline

    s = _settings(args)
    p = Pipeline(s, source=args.source, show=args.show, semantic=not args.no_semantic, vlm_name=args.vlm, loop=args.loop)
    api = s.pipeline.get("api", {})
    if api.get("enabled", True) and not args.no_api:
        serve(p, api.get("host", "127.0.0.1"), api.get("port", 8765))
        print(f"API on http://{api.get('host', '127.0.0.1')}:{api.get('port', 8765)}  (/status, /ask, /decide, /frame.jpg)")
        print(f"Dashboard: http://{api.get('host', '127.0.0.1')}:{api.get('port', 8765)}/", flush=True)
    print(f"detector={p.detector.name} vlm={p.semantic.vlm_name if p.semantic else 'off'} logs={p.run_dir}", flush=True)
    summary = p.run(max_seconds=args.seconds)
    print(json.dumps({k: v for k, v in summary.items() if k != "incidents"}, indent=2, default=str))
    if args.hold and api.get("enabled", True) and not args.no_api:
        print("Source finished; the dashboard stays up with the final state. Ctrl+C to exit.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    return 0


def cmd_ask(args) -> int:
    """One-shot: open the camera, fill the buffer for a moment, ask the VLM."""
    from .pipeline import Pipeline

    s = _settings(args)
    p = Pipeline(s, source=args.source, vlm_name=args.vlm)
    import threading

    t = threading.Thread(target=p.run, kwargs={"max_seconds": args.warmup + 600}, daemon=True)
    t.start()
    time.sleep(args.warmup)
    try:
        res = p.ask(args.question, offsets=(-1.0, 0.0), decide=args.decide)
        print(json.dumps(res, indent=2, default=str))
    finally:
        p._stop.set()
        t.join(timeout=30)
    return 0


def cmd_capture(args) -> int:
    """Grab frames from the camera for labelling; writes a samples.jsonl template."""
    from .camera import open_camera
    from .util import encode_jpeg

    s = _settings(args)
    cam = open_camera(s.pipeline.get("camera", {}), args.source)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    rows, last, t0 = [], -1e9, None
    try:
        while len(rows) < args.count:
            f = cam.read()
            if f is None:
                break
            t0 = f.t if t0 is None else t0
            if f.t - last < args.every:
                continue
            last = f.t
            name = f"frames/{time.strftime('%Y%m%d-%H%M%S')}-{f.index:06d}.jpg"
            (out / name).write_bytes(encode_jpeg(f.image, 90))
            rows.append({"id": Path(name).stem, "images": [name], "times": [0.0], "labels": {}})
            print(f"\r{len(rows)}/{args.count}", end="", flush=True)
    finally:
        cam.close()
    with open(out / "samples.jsonl", "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"\n{len(rows)} frames -> {out}; fill in `labels` in samples.jsonl (see docs/EXPERIMENT.md)")
    return 0


def cmd_bench(args) -> int:
    from . import bench
    from .bench.report import build

    from .config import parse_override, set_dotted

    s = _settings(args)
    bcfg = load_yaml(s.path(args.bench))
    for item in args.bench_set or []:
        set_dotted(bcfg, *parse_override(item))
    if args.tags:
        bcfg["sample_tags"] = list(args.tags)
    out = bench.new_run_dir(s, "vision-bench" if args.kind == "vision" else args.kind, args.out)
    if args.kind == "vision":  # writes its own report.md (bench/vision_report.py), phase by phase
        from .bench import vision

        vision.run(s, bcfg, out)
        print(f"\nresults: {out / 'vision_results.json'}"
              + (f"\nreport: {out / 'report.md'}" if (out / "report.md").exists() else ""))
        return 0
    if args.kind == "detector":
        from .bench.detector_bench import run
        run(s, bcfg, out)
    elif args.kind == "vlm":
        from .bench.vlm_bench import run
        run(s, bcfg, out, models=args.models, limit=args.limit)
    elif args.kind == "openjev":
        from .bench.openjev_bench import run
        run(s, bcfg, out, Path(args.vlm_run) if args.vlm_run else None)
    elif args.kind == "replay":
        from .bench.replay_bench import run
        run(s, bcfg, out)
    report = build(out, s)
    print(f"\nreport: {report}")
    return 0


def cmd_report(args) -> int:
    from .bench.report import build

    print(build(args.run_dir, _settings(args)))
    return 0


def cmd_models(args) -> int:
    from . import models as m

    s = _settings(args)
    if args.action == "list":
        for r in m.vlm_status(s):
            size = f"{r['size_mb']:>6} MB" if r["present"] else f"  -> {r['hint']}"
            print(f"[{'x' if r['present'] else ' '}] {r['name']:24s} {r['family'] or '':11s} {r['params'] or '':5s} "
                  f"{r['quant'] or '':24.24s} {r['backend']:12s}{size}")
        for name, d in s.models.get("deciders", {}).items():
            if d["backend"] == "laya_onnx":
                from .decision.laya import MODEL_FILES

                have = s.path(d["model_dir"]).joinpath(MODEL_FILES[d["precision"]]).exists()
            else:
                have = s.path(d["model_dir"]).joinpath("onnx", f"decoder_{d['precision']}.onnx").exists()
            print(f"[{'x' if have else ' '}] {name:24s} decider ({d['backend']}, {d['precision']})"
                  + ("" if have else f"  -> edgewatch models download {name}"))
        return 0
    if args.action == "download":
        for name in args.names:
            if s.models.get("deciders", {}).get(name, {}).get("backend") == "laya_onnx":
                from .decision.laya_setup import install

                install(s, name)
            elif name in s.models.get("deciders", {}):
                m.download_decider(s, name)
            else:
                m.download_vlm(s, name)
        return 0
    if args.action == "quantize":
        for name in args.names:
            m.quantize_vlm(s, name)
        return 0
    if args.action == "download-hef":
        from .perception.hailo_detector import hailo_architecture

        arch = (args.arch or hailo_architecture() or "").lower()
        if arch not in ("hailo8", "hailo8l", "hailo10h"):
            sys.exit("unknown Hailo architecture: pass --arch hailo8|hailo8l|hailo10h")
        for model in args.names or [s.pipeline["detector"].get("model", "yolov8n")]:
            m.download_hef(s, model, arch)
        return 0
    if args.action == "download-onnx":
        for model in args.names or ["yolov8n"]:
            m.download_onnx(s, model)
        return 0
    return 1


def cmd_openjev(args) -> int:
    from . import installers

    s = _settings(args)
    if args.action == "install":
        installers.install_openjev(s.root, args.backend)
        return 0
    cmd, env = installers.openjev_command(s.root, args.backend, args.host, args.port)
    print(f"OpenJev ({args.backend}) on http://{args.host}:{args.port} — first start downloads the weights")
    return subprocess.call(cmd, env=env)


def cmd_liquid(args) -> int:
    from . import installers
    from .vlm import liquid_python

    s = _settings(args)
    lcfg = s.models.get("liquid", {})
    if args.action == "install":
        installers.install_liquid(s.root, lcfg)
        return 0
    if args.action == "export-vl":
        out = installers.export_lfm25_vl(s.root, lcfg, args.precision, s.path(args.out or "models/onnx"),
                                         keep_fp32=args.keep_fp32)
        print(f"export -> {out}")
        return 0
    script = Path(__file__).with_name("vlm").joinpath("liquid_server.py")
    if args.action == "serve-vl":
        model = s.path(args.model or "models/onnx/exports/LFM2.5-VL-1.6B-ONNX")
        mode = "vl"
    else:
        from .models import decider_spec

        spec = decider_spec(s, args.decider)
        model, mode = s.path(spec["model_dir"]), "d1"
        args.precision = [args.precision[0] if args.precision else spec["precision"]]
    cmd = [str(liquid_python(s)), str(script), "--mode", mode, "--model", str(model), "--port", str(args.port),
           "--host", args.host]
    if args.precision:
        cmd += ["--precision", args.precision[0]]
    return subprocess.call(cmd)


def cmd_laya(args) -> int:
    from .decision import laya_setup

    s = _settings(args)
    name = args.model or s.pipeline.get("laya", {}).get("model", "laya-en-int8")
    if args.action == "install":
        laya_setup.install(s, name, keep_source=args.keep_source)
        return 0
    from .decision.laya import open_decider

    dec = open_decider(s, name, threads=args.threads)
    print(f"{name}: {dec.model.path.name}, loaded in {dec.model.load_s:.1f} s", flush=True)
    if args.action == "check":
        fx = laya_setup.fixtures_path(s, name)
        if fx is None:
            print("no reference rows published for this checkpoint (English and typed-decisions only)")
            return 1
        r = laya_setup.check(dec.model, fx, limit=args.limit)
        print(json.dumps(r, indent=2))
        exact = r["token_ids_equal"] == r["markers_equal"] == r["argmax_equal"] == r["rows"]
        if dec.model.precision == "fp32":
            ok = exact and r["max_abs_dp"] < 1e-3
            print("PASS: matches official laya 0.3.4" if ok else "FAIL: differs from official laya 0.3.4")
            return 0 if ok else 1
        print(f"{dec.model.precision}: {r['argmax_equal']}/{r['rows']} top answers as official laya, "
              f"largest probability difference {r['max_abs_dp']:.3f}")
        return 0
    text = args.text or sys.stdin.read()
    d = dec.decide(text, s.questions["questions"])
    print(json.dumps(d.to_dict(), indent=2))
    return 0


def cmd_emotion(args) -> int:
    s = _settings(args)
    ecfg = s.pipeline.get("emotion", {}) or {}
    models_dir = s.path(ecfg.get("models_dir", "models/emotion"))
    if args.action == "install":
        from .emotion.faces import install, needed_files

        from .emotion import catalog

        if args.catalog:  # every catalog file with a source; built and copied files say how to get them
            files = [c.file for c in catalog.CLASSIFIERS.values()] + [d.file for d in catalog.DETECTORS.values()]
            files += list(catalog.SOURCES.values())
            failed = []
            for f in files:
                if not f.urls and not (models_dir / f.name).exists():
                    print(f"  {f.name}: missing: {f.how}")
                    continue
                try:  # one bad file is reported and the others still come
                    p = catalog.fetch(f, models_dir)
                except Exception as e:
                    print(f"  {f.name}: failed: {type(e).__name__}: {e}", flush=True)
                    failed.append(f.name)
                    continue
                print(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB  {catalog.sha256_file(p)}", flush=True)
            if failed:
                print(f"{len(failed)} file(s) failed: {', '.join(failed)}")
            return 1 if failed else 0
        installed = install(models_dir, needed_files(ecfg))
        for p in installed:
            print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")
        for f in catalog.needed(ecfg):  # the config's catalog files that are not faces.MODEL_FILES (installed above)
            if f.urls and f.name not in {p.name for p in installed}:
                p = catalog.fetch(f, models_dir)
                print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")
        if ecfg.get("backend") == "ferplus":
            fer = s.path(ecfg.get("ferplus_model") or models_dir / "ferplus_pd.onnx")
            print(f"  {fer.name}: " + (f"{fer.stat().st_size / 1e6:.2f} MB" if fer.exists() else
                  "missing: convert it once with scripts/convert_fer_model.py (docs/EMOTION_FER.md)"))
        return 0
    if args.action == "record":
        from .emotion.bench import record

        record(s, args.source if args.source is not None else 0, args.seconds or 60,
               Path(args.out or f"data/emotion/{time.strftime('%Y%m%d-%H%M%S')}.mp4"))
        return 0
    if args.action == "bench":
        from .emotion.bench import bench

        if not args.source:
            sys.exit("emotion bench needs --source <video file> (record one with: emotion record)")
        out = Path(args.out or s.path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-emotion-bench")
        r = bench(args.configs or ["configs/emotion.yaml", "configs/emotion_fer.yaml"], Path(args.source), s.root, out,
                  states_every_s=args.states)
        print((out / "report.md").read_text(encoding="utf-8"))
        return 0
    if args.action == "verify":
        from .emotion.verify import verify_models

        ok, lines = verify_models(s)
        print("\n".join(lines))
        return 0 if ok else 1
    if args.action == "check":
        from .emotion.check import compare

        if ecfg.get("backend", "onnx") != "onnx":
            print("emotion check compares deepface's emotion graph with the deepface package (backend: onnx). "
                  "For the ferplus model, scripts/convert_fer_model.py checks the ONNX file against its .tflite.")
            return 1

        folder = Path(args.images)
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        r = compare(images, models_dir, args.detector or ecfg.get("detector", "yunet"))
        rows = r["pipeline"].pop("rows")
        print(json.dumps(r, indent=2))
        for row in rows:
            print(f"  {row['image']:28s} deepface {row['deepface_top']:9s} edgewatch {str(row['edgewatch_top']):9s} "
                  f"iou {row['iou']}  max|dp| {row['max_abs_diff']}")
        return 0
    from .api import EMOTION_DASHBOARD, serve
    from .emotion.pipeline import EmotionPipeline

    p = EmotionPipeline(s, source=args.source, loop=args.loop, vlm_name=args.vlm, structure=args.structure)
    api = s.pipeline.get("api", {})
    if api.get("enabled", True) and not args.no_api:
        serve(p, api.get("host", "127.0.0.1"), api.get("port", 8765), dashboard=EMOTION_DASHBOARD)
        print(f"Dashboard: http://{api.get('host', '127.0.0.1')}:{api.get('port', 8765)}/", flush=True)
    print(f"source={p.source_name} detector={p.detector.name} classifier={p.model.name} "
          f"structure={p.structure.name if p.structure else 'off'} "
          f"vlm={p.describer.name if p.describer else 'off'} logs={p.run_dir}", flush=True)
    try:
        summary = p.run(max_seconds=args.seconds)
    except KeyboardInterrupt:
        summary = p.summary()
    print(json.dumps(summary, indent=2, default=str))
    if args.hold and api.get("enabled", True) and not args.no_api:
        print("Source finished; the dashboard stays up with the final state. Ctrl+C to exit.", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    return 0


def cmd_doctor(args) -> int:
    from .doctor import run

    return run(_settings(args))


def cmd_demo_set(args) -> int:
    from .demo_set import build

    build(_settings(args), Path(args.video), Path(args.out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="edgewatch", description=__doc__)
    ap.add_argument("--config", help="pipeline config (default configs/pipeline.yaml)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a config key, e.g. semantic.vlm=qwen3-vl-2b-q4")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="live pipeline with the local API and dashboard")
    p.add_argument("--source", help="demo | picamera2 | camera index | rtsp://... | video file")
    p.add_argument("--vlm")
    p.add_argument("--seconds", type=float)
    p.add_argument("--show", action="store_true", help="preview window (needs a display)")
    p.add_argument("--loop", action="store_true", help="loop a video file")
    p.add_argument("--hold", action="store_true", help="keep the dashboard up after a video file ends")
    p.add_argument("--no-semantic", action="store_true", help="perception only")
    p.add_argument("--no-api", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("ask", help="one question about the camera, answered by the VLM")
    p.add_argument("question")
    p.add_argument("--source")
    p.add_argument("--vlm")
    p.add_argument("--warmup", type=float, default=2.0)
    p.add_argument("--decide", action="store_true", help="also run the OpenJev questions")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("capture", help="save frames for labelling")
    p.add_argument("--out", required=True)
    p.add_argument("--source")
    p.add_argument("--every", type=float, default=2.0)
    p.add_argument("--count", type=int, default=100)
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("bench", help="run a benchmark")
    p.add_argument("kind", choices=["detector", "vlm", "openjev", "replay", "vision"])
    p.add_argument("--bench", default="configs/bench.yaml")
    p.add_argument("--out")
    p.add_argument("--models", nargs="*", help="VLMs to run (default: bench.yaml)")
    p.add_argument("--limit", type=int, help="first N samples only")
    p.add_argument("--tags", nargs="*", help="only samples with these tags, e.g. event")
    p.add_argument("--vlm-run", help="VLM run whose narrations the decision layer reads")
    p.add_argument("--bench-set", action="append", metavar="KEY=VALUE",
                   help="override a bench.yaml key, e.g. vlm.repeats=1 or openjev.state_modes=[context]")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("report", help="rebuild report.md for a run")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("models", help="list / download / quantize models")
    p.add_argument("action", choices=["list", "download", "quantize", "download-hef", "download-onnx"])
    p.add_argument("names", nargs="*")
    p.add_argument("--arch", help="hailo8 | hailo8l | hailo10h (default: detected)")
    p.set_defaults(fn=cmd_models)

    p = sub.add_parser("openjev", help="install / run OpenJev with a CPU backend")
    p.add_argument("action", choices=["install", "run"])
    p.add_argument("--backend", default="verdict", choices=["verdict", "laya"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(fn=cmd_openjev)

    p = sub.add_parser("liquid", help="Liquid4All/onnx-export: LFM2.5-VL ONNX and d1")
    p.add_argument("action", choices=["install", "export-vl", "serve-vl", "serve-d1"])
    p.add_argument("--precision", nargs="*", default=None, help="q4 q8 (export-vl), one for serve-*")
    p.add_argument("--out")
    p.add_argument("--model", help="export folder for serve-vl")
    p.add_argument("--decider", default="d1-2b-q4")
    p.add_argument("--keep-fp32", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8182)
    p.set_defaults(fn=cmd_liquid)

    p = sub.add_parser("laya", help="Laya decisions in-process (ONNX, no PyTorch): install / check / predict")
    p.add_argument("action", choices=["install", "check", "predict"])
    p.add_argument("text", nargs="?", help="predict: the state text (default: stdin)")
    p.add_argument("--model", help="a models.yaml decider, e.g. laya-en-int8 (default: laya.model)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, help="check: first N reference fixtures only")
    p.add_argument("--keep-source", action="store_true", help="install: keep the downloaded safetensors")
    p.set_defaults(fn=cmd_laya)

    p = sub.add_parser("emotion", help="facial emotion recognition on a camera, streamed (configs/emotion.yaml)")
    p.add_argument("action", choices=["install", "run", "check", "verify", "record", "bench"])
    p.add_argument("--catalog", action="store_true",
                   help="install: fetch every catalog model (detectors, classifiers, porting sources), verified by sha256")
    p.add_argument("--configs", nargs="*", help="bench: configs to compare (default emotion.yaml and emotion_fer.yaml)")
    p.add_argument("--states", type=float, nargs="?", const=0.2, metavar="SECONDS",
                   help="bench: also save each config's /state every SECONDS of clip time (default 0.2) to "
                        "<out>/<config>/states.jsonl, for replay by /state consumers such as IRO's decider")
    p.add_argument("--out", help="record: the video file; bench: the report folder")
    p.add_argument("--source", help="run: camera index (0 = webcam), video file or URL")
    p.add_argument("--seconds", type=float)
    p.add_argument("--loop", action="store_true", help="loop a video file")
    p.add_argument("--hold", action="store_true", help="keep the dashboard up after a video file ends")
    p.add_argument("--no-api", action="store_true")
    p.add_argument("--vlm", help="run: also describe the person with this VLM (e.g. lfm25-vl-450m-ort-q4-vq8)")
    p.add_argument("--structure", choices=["mediapipe", "mtcnn", "haar"],
                   help="run: show facial landmarks / mesh and movement beside the stream, with this backend")
    p.add_argument("--images", help="check: folder of face photos to compare with the deepface package")
    p.add_argument("--detector", choices=["yunet", "haar"], help="check: detector to compare")
    p.set_defaults(fn=cmd_emotion)

    p = sub.add_parser("doctor", help="check the setup")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("demo-set", help="build a small labelled set from the VisionLearning demo video")
    p.add_argument("--video", default=str(Path.home() / "Downloads" / "VisionLearning_Project.mp4"))
    p.add_argument("--out", default="data/demo")
    p.set_defaults(fn=cmd_demo_set)

    args = ap.parse_args(argv)
    if args.cmd == "liquid" and args.action == "export-vl" and not args.precision:
        args.precision = ["q4", "q8"]
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
