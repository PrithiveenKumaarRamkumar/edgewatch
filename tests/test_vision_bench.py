"""bench vision: conditions, Pi estimates, the phases and their merged results, the report and the CLI route."""
from __future__ import annotations

import builtins
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import psutil
import pytest

from edgewatch.bench import vision
from edgewatch.bench.vision_report import render
from edgewatch.config import Settings
from edgewatch.emotion.catalog import CLASSIFIERS, DETECTORS, PERSON, PUBLISHED
from edgewatch.emotion.classifier import EMOTIONS, FERPLUS_LABELS

MINI = ("Mini-Xception's published 66% was chosen on PublicTest+PrivateTest, so its PrivateTest score here is "
        "slightly optimistic.")
COND = {"time": "2026-11-11 20:00:00", "host": "bench-host", "platform": "TestOS-1.0", "machine": "x86_64",
        "cpu_model": "Test CPU 9000", "cores_physical": 4, "cores_logical": 8, "ram_gb": 16.0,
        "power": {"on_ac": True, "battery_pct": 100.0}, "cpu_load_pct": 3.0,
        "versions": {"python": "3.14.10", "numpy": "2.5.4", "onnxruntime": "1.31.1", "opencv": "5.0.0", "mediapipe": None},
        "pi": {}}


def _lat(ms):
    return {"n": 200, "p50_ms": ms, "p95_ms": ms * 1.25, "mean_ms": ms * 1.1}


def _run(threads, ms, pi=None, max_side=None, **kw):
    return {"threads": threads, "max_side": max_side, "latency": _lat(ms), "infer_latency": None, "rss_load_mb": 90.0,
            "rss_peak_mb": 95.0, "error": None, "pi": pi, **kw}


def _scores(acc, labels, n=100):
    k = len(labels)
    return {"n": n, "accuracy": acc, "macro_f1": acc - 0.05, "per_class_recall": {lab: acc for lab in labels},
            "confusion": [[10 if i == j else 1 for j in range(k)] for i in range(k)], "mean_top_p": 0.7,
            "mean_norm_entropy": 0.4, "ece": 0.05}


N7, N8 = 2000, 2016      # FER+ rows: not the real 3,137 and 3,153, so the report must take its counts from the results


def _synthetic():
    est = {"ms": 6.0, "low": 3.0, "high": 9.0}
    return {
        "accuracy": {"conditions": COND, "wall_s": 30.0, "rows": 3589, "models": {
            "mini_xception": {"fer2013": _scores(0.62, EMOTIONS), "ferplus": _scores(0.70, EMOTIONS, N7)},
            "mini_xception_int8": {"fer2013": _scores(0.60, EMOTIONS), "ferplus": _scores(0.69, EMOTIONS, N7)},
            "ferplus": {"fer2013": _scores(0.40, EMOTIONS), "ferplus": _scores(0.50, EMOTIONS, N7),
                        "ferplus8": _scores(0.48, FERPLUS_LABELS, N8)},
            "mobilefacenet": {"fer2013": _scores(0.30, EMOTIONS), "ferplus": _scores(0.35, EMOTIONS, N7)},
            "ferplus_vgg13": {"missing": "how"}}},
        "speed": {"conditions": COND, "wall_s": 100.0,
                  "settings": {"timing": {"warmup": 20, "min_runs": 200, "min_seconds": 5, "max_seconds": 60}},
                  "classifiers": {
                      "mini_xception": {"precision": "fp32", "runtime": "ort", "file_mb": 0.24, "params": 58_000,
                                        "runs": [_run(1, 2.0, est)]},
                      "mini_xception_int8": {"precision": "int8", "runtime": "ort", "file_mb": 0.11, "params": 58_000,
                                             "runs": [_run(1, 1.0)]},
                      "ferplus_vgg13": {"missing": "how"}},
                  "detectors": {}, "person": {
                      "yolov8n_640": {"precision": "fp32", "runtime": "ort", "file_mb": 12.9, "params": 3_200_000,
                                      "runs": [_run(4, 80.0, {"ms": 240.0, "low": 120.0, "high": 360.0},
                                                    infer_latency=_lat(66.2))]}},
                  "anchor": {"key": "yolov8n_640", "threads": 4, "infer_p50_ms": 66.2}},
        "person": {"conditions": COND, "wall_s": 5.0, "models": {"yolov8n_640": {"n": 49, "found": 48, "recall": 48 / 49}},
                   "published": PUBLISHED},
        "report": {"conditions": COND, "wall_s": 0.1,
                   "pi": {"anchor": "yolov8n_640", "anchor_threads": 4, "anchor_ms": 66.2, "pi5_ms": 198.69,
                          "factor": 3.0, "band": 0.5}},
    }


def _sections(md: str) -> dict[str, str]:
    parts = md.split("\n## ")[1:]
    return {p.split("\n", 1)[0]: p for p in parts}


def _table(md: str, header: str) -> list[list[str]]:
    """The cells of the first markdown table whose header line contains `header`."""
    lines = md.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|") and header in line)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def test_pi_estimate_only_for_fp32_onnx_runtime():
    assert vision.pi_estimate(10, "fp32", "ort", 2.0) == {"ms": 20, "low": 10, "high": 30}
    for precision, runtime in (("int8", "ort"), ("fp32", "opencv"), ("fp16", "mediapipe")):
        assert vision.pi_estimate(10, precision, runtime, 2.0) is None
    assert vision.pi_estimate(10, "fp32", "ort", None) is None


def test_conditions_survive_missing_sensors(monkeypatch):
    real_open = builtins.open

    def guarded(path, *a, **kw):
        if str(path).replace("\\", "/").startswith(("/sys", "/proc")):
            raise OSError(f"{path}: not on this machine")
        return real_open(path, *a, **kw)

    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda *a, **kw: None)
    monkeypatch.setattr(builtins, "open", guarded)
    c = vision.conditions()
    assert c["power"] == {"on_ac": None, "battery_pct": None, "plan": None}
    assert set(c) == {"time", "host", "platform", "machine", "cpu_model", "cores_physical", "cores_logical", "ram_gb",
                      "power", "cpu_load_pct", "versions", "pi"}
    assert set(c["versions"]) == {"python", "numpy", "onnxruntime", "opencv", "mediapipe"}
    assert not {"model", "throttled", "governor"} & set(c["pi"])      # unreadable here: left out, not guessed


def test_render_labels_estimates_published_and_missing():
    md = render(_synthetic())
    lines = md.splitlines()
    assert any(line.startswith("| C3 mini_xception |") and "6.0 (3.0–9.0) estimate" in line for line in lines)
    assert any(line.startswith("| C3 mini_xception_int8 |") and "needs the Pi run" in line for line in lines)
    person = _sections(md)["6. Person detector"]
    assert "37.3" in person and "published" in person and "48/49" in person
    assert "missing: how" in md and MINI in md
    conditions = [line for line in lines if "bench-host" in line]
    assert conditions and all("Test CPU 9000" in line and "AC" in line for line in conditions)


def test_rows_timed_on_battery_or_beside_other_load_are_flagged():
    r = _synthetic()
    r["speed"]["conditions"] = {**COND, "power": {"on_ac": True, "battery_pct": 100.0, "plan": "Balanced"}}
    r["speed"]["classifiers"]["mini_xception"]["runs"][0]["loop"] = {"on_ac": False, "other_cpu_pct": 3.0}
    r["speed"]["classifiers"]["mini_xception_int8"]["runs"][0]["loop"] = {"on_ac": True, "other_cpu_pct": 31.0}
    r["speed"]["person"]["yolov8n_640"]["runs"][0]["loop"] = {"on_ac": True, "other_cpu_pct": 24.9}
    r["e2e"] = {"conditions": COND, "runs": [
        {"config": "configs/emotion.yaml", "clip": "faces_640x480.mp4", "max_side": 320, "person": None, "every_s": None,
         "frames": 10, "ms_per_frame": 30.0, "fps": 33.3, "cpu_pct_mean": 150.0, "detector_ms": {"p50": 20.0},
         "emotion_ms": {"p50": 5.0}, "person_ms": [], "loop": {"on_ac": False, "other_cpu_pct": 40.0}}]}
    md = render(r)
    header = next(line for line in md.splitlines() if line.startswith("| Model | Threads |"))
    assert header.rstrip().endswith("| Flag |")
    speed = {row[0]: row[-1] for row in _table(md, "| Model | Threads |")}
    assert speed == {"C3 mini_xception": "battery", "C3 mini_xception_int8": "other load 31%", "C4 ferplus_vgg13": "–"}
    person = {row[0]: row[-1] for row in _table(md, "| session.run p50 ms |")}
    assert person == {"P1 yolov8n_640": "–"}                  # 24.9% of the machine: under the 25% line
    e2e, = _table(md, "| Config | Clip |")
    assert e2e[-1] == "battery; other load 40%"
    conditions = _sections(md)["1. Conditions"]
    assert "power AC, battery 100%, plan Balanced" in conditions and "25%" in conditions


def test_a_loop_the_pi_throttled_during_is_flagged():
    r = _synthetic()
    loops = {"mini_xception": {"throttled_before": "0x0", "throttled": "0x4"},                # throttled at the end
             "mini_xception_int8": {"throttled_before": "0x0", "throttled": "0x50000"}}       # came and went in it
    for key, loop in loops.items():
        r["speed"]["classifiers"][key]["runs"][0]["loop"] = {"other_cpu_pct": 2.0, **loop}
    r["speed"]["person"]["yolov8n_640"]["runs"][0]["loop"] = {"other_cpu_pct": 2.0, "throttled_before": "0x50000",
                                                              "throttled": "0x50000"}         # before the loop only
    md = render(r)
    speed = {row[0]: row[-1] for row in _table(md, "| Model | Threads |")}
    assert speed["C3 mini_xception"] == "throttled 0x4"
    assert speed["C3 mini_xception_int8"] == "throttled during 0x50000"
    person = {row[0]: row[-1] for row in _table(md, "| session.run p50 ms |")}
    assert person == {"P1 yolov8n_640": "–"}
    assert "throttled during" in _sections(md)["1. Conditions"]


def test_score_quality_names_iros_emotion_gates_not_layas_scene_gate():
    quality = _sections(render(_synthetic()))["2. Emotion classifiers"]
    assert "45%" not in quality
    line = next(x for x in quality.splitlines() if x.startswith("Score quality"))
    assert "0.5" in line and "1 s" in line and "0.55" in line and "iro.toml" in line


def test_report_wording_says_what_each_number_is():
    from edgewatch.bench.vision_metrics import face_width_table

    r = _synthetic()
    r["speed"]["conditions"] = {**COND, "cores_physical": None, "pi": {"governor": "ondemand", "page_size": 4096}}
    r["detectors"] = {"face_widths": face_width_table()}
    md = render(r)
    s = _sections(md)
    assert "| Process peak RSS MB (lifetime, incl. loading) |" in md and "| Peak RSS MB |" not in md
    speed_line = next(line for line in s["1. Conditions"].splitlines() if line.startswith("- **speed**"))
    assert "unknown cores" in speed_line and "None" not in speed_line
    assert "System: governor ondemand, page_size 4096" in speed_line and "Pi:" not in speed_line   # not a Pi
    quality = s["2. Emotion classifiers"]
    assert "Normalised entropy:" in quality and "ECE (expected calibration error):" in quality
    assert "computed" in md.split("\n## ")[0]                                       # the intro labels them
    assert s["5. Face width IRO sees"].startswith("5. Face width IRO sees\n\nComputed, not measured:")
    assert "published comparisons" in s["8. How the Pi estimates were made"]


def test_render_int8_rows_and_colour_models():
    md = render(_synthetic())
    int8 = [line for line in md.splitlines() if line.startswith("| C3 mini_xception_int8 |")]
    assert any("FER2013 -2.0 pp" in line and "FER+ -1.0 pp" in line for line in int8)    # accuracy against its fp32 model
    assert any("2.00×" in line for line in int8)                                         # 2.0 ms / 1.0 ms at 1 thread
    table = _table(md, "| FER2013 macro-F1 rank | FER+ macro-F1 rank |")
    ranks = {row[0]: (row[1], row[2]) for row in table}
    assert ranks["C3 mini_xception"] == ("1", "1") and ranks["C3 mini_xception_int8"] == ("2", "2")   # by macro-F1
    assert ranks["C2 ferplus"] == ("3", "3")              # the 8-class model, ranked on the same 7-class FER+ basis
    assert ranks["C7 mobilefacenet"] == ("not ruled out: colour models scored on a grey test set",) * 2
    assert ranks["C4 ferplus_vgg13"][0].startswith("missing: how")
    assert "| Rank |" not in md and "mean of the two" not in md                                     # no combined rank
    header = next(line for line in md.splitlines() if "| FER2013 macro-F1 rank |" in line)
    assert "| FER+ 8-class accuracy | FER+ 8-class macro-F1 |" in header
    by_model = {row[0]: row for row in table}
    eight = header.strip("|").split("|").index(" FER+ 8-class accuracy ")
    assert by_model["C2 ferplus"][eight:eight + 2] == ["48.0%", "0.430"] and by_model["C3 mini_xception"][eight] == "–"
    note = _sections(md)["2. Emotion classifiers"]
    assert "FER+-trained C2 and C4" in note and "FER2013-trained C1, C3, C5 and C6" in note
    assert "2,000 rows" in note and "2,016 rows" in note and "3,137" not in md and "3,153" not in md   # from the results
    per_class = _sections(md)["3. Per-class recall and confusion matrices"]
    assert "| contempt |" in next(line for line in per_class.splitlines() if line.startswith("| Model |")
                                   and "contempt" in line)                  # the 8-class models' own FER+ recall


def test_speed_tables_show_the_mean_n_and_the_timing_used():
    md = render(_synthetic())
    header = next(line for line in md.splitlines() if line.startswith("| Model | Threads |"))
    assert "| p50 ms | p95 ms | mean ms | n |" in header
    row = next(r for r in _table(md, "| Model | Threads |") if r[:2] == ["C3 mini_xception", "1"])
    assert row[2:6] == ["2.00", "2.50", "2.20", "200"]                                   # p50, p95, mean, n
    assert "20 warm-up calls, then calls until at least 200 calls and 5 s, or 60 s at most" in md


def test_licences_and_training_data_are_listed():
    results = {"speed": {"detectors": {
        "retinaface": {"precision": "fp32", "runtime": "ort", "file_mb": 1.7, "params": 423_264, "runs": []},
        "mediapipe": {"precision": "fp16", "runtime": "mediapipe", "file_mb": 0.2, "params": None, "runs": []}}},
        "person": {"models": {"yolov8n_640": {"n": 49, "found": 39, "recall": 39 / 49}}, "published": PUBLISHED}}
    md = render(results)
    files = {row[0]: row for row in _table(md, "| Detector | File MB |")}
    assert "WIDER FACE" in files["D4 retinaface"] and "Google's own data, per its model card" in files["D2 mediapipe"]
    person = {row[0]: row for row in _table(md, "| Model | COCO val2017 mAP50-95 |")}
    assert "AGPL-3.0 (Ultralytics)" in person["P1 yolov8n_640"] and "COCO" in person["P1 yolov8n_640"]
    assert "as recorded in the design and research notes; recheck before any product use" in md.lower()
    terms = dict(row[:2] for row in _table(md, "| Training data | Terms |"))
    assert terms["FER+ labels"] == "MIT (Microsoft)" and terms["WIDER FACE"] == "research-only"
    assert terms["COCO"] == "annotations CC BY 4.0, images under Flickr's terms"
    assert set(terms) == {"FER2013", "FER+ labels", "RAF-DB", "AffectNet", "ImageNet", "WIDER FACE", "COCO"}
    assert terms["FER2013"].startswith("no explicit licence")


def test_on_a_pi_the_latencies_are_measured_not_estimated(settings, tmp_path):
    r = _synthetic()
    r["speed"]["conditions"] = {**COND, "pi": {"model": "Raspberry Pi 5 Model B Rev 1.0", "throttled": "0x0"}}
    vision.phase_report(settings, VCFG, r, tmp_path)
    assert r["report"]["pi"]["factor"] is None and r["report"]["pi"]["measured_on"].startswith("Raspberry Pi 5")
    assert all(run["pi"] is None for group in ("classifiers", "person") for e in r["speed"][group].values()
               for run in e.get("runs", []))
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    rows = [line for line in md.splitlines() if "measured on the Pi" in line
            and line.startswith(("| C3 mini_xception |", "| C3 mini_xception_int8 |", "| P1 yolov8n_640 |"))]
    assert len(rows) == 3 and not any("estimate" in line or "needs the Pi run" in line for line in rows)
    assert "| 2.00 measured on the Pi |" in rows[0]
    r["speed"]["classifiers"]["mini_xception"]["runs"][0]["latency"] = None          # a run with no latency
    md = render(r)
    header = next(line for line in md.splitlines() if line.startswith("| Model | Threads |"))
    pi_col = [c.strip() for c in header.strip().strip("|").split("|")].index("Pi 5 p50 ms (measured on the Pi)")
    row = next(row for row in _table(md, "| Model | Threads |") if row[0] == "C3 mini_xception")
    assert row[pi_col] == "–"
    s = _sections(md)
    assert "Measured on the Pi itself" in s["8. How the Pi estimates were made"]
    waits = s["9. What waits for the Pi run and for a colour test set"]
    assert "**The Pi run**" not in waits and "A colour test set" in waits and "IRO's real camera settings" in waits


def test_render_of_an_empty_run_says_not_run_in_every_section():
    md = render({})
    sections = _sections(md)
    assert len(sections) == 9
    for title, body in sections.items():
        assert "not run" in body, title
    assert MINI in md


def test_phases_merge_into_one_results_file(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(vision, "conditions", lambda: {"time": "now"})
    monkeypatch.setattr(vision, "phase_speed", lambda s, v, r, out: {"classifiers": {"deepface": {"missing": "x"}}})
    monkeypatch.setattr(vision, "phase_report", lambda s, v, r, out: {"pi": {"factor": None}})
    vision.run(settings, {"vision": {"phases": ["speed"]}}, tmp_path)
    vision.run(settings, {"vision": {"phases": ["report"]}}, tmp_path)
    data = json.loads((tmp_path / "vision_results.json").read_text(encoding="utf-8"))
    assert data["speed"]["classifiers"] == {"deepface": {"missing": "x"}} and data["report"]["pi"] == {"factor": None}
    assert data["speed"]["conditions"] == data["report"]["conditions"] == {"time": "now"}
    assert "wall_s" in data["speed"] and "wall_s" in data["report"]
    with pytest.raises(ValueError, match="unknown vision phase"):
        vision.run(settings, {"vision": {"phases": ["sped"]}}, tmp_path)


def test_a_failed_phase_keeps_earlier_results_and_later_phases_still_run(monkeypatch, tmp_path, settings):
    def broken(s, v, r, out):
        raise RuntimeError("the accuracy phase broke")

    monkeypatch.setattr(vision, "conditions", lambda: {"time": "now"})
    monkeypatch.setattr(vision, "phase_prepare", lambda s, v, r, out: {"files": {"deepface": {"file": "x.onnx"}}})
    monkeypatch.setattr(vision, "phase_accuracy", broken)
    monkeypatch.setattr(vision, "phase_report", lambda s, v, r, out: {"pi": {"factor": None}})
    results = vision.run(settings, {"vision": {**VCFG, "phases": ["prepare", "accuracy", "report"]}}, tmp_path)
    data = json.loads((tmp_path / "vision_results.json").read_text(encoding="utf-8"))
    assert data["prepare"]["files"] == {"deepface": {"file": "x.onnx"}}            # kept on disk
    assert data["accuracy"]["error"] == "RuntimeError: the accuracy phase broke"
    assert "the accuracy phase broke" in data["accuracy"]["traceback"] and "wall_s" in data["accuracy"]
    assert data["report"]["pi"] == {"factor": None} and results["report"]["pi"] == {"factor": None}   # still ran
    md = render(data)
    assert "error: RuntimeError: the accuracy phase broke" in _sections(md)["1. Conditions"]
    assert "the accuracy phase failed (RuntimeError: the accuracy phase broke)" in _sections(md)["2. Emotion classifiers"]


def test_results_are_written_atomically(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(vision, "conditions", lambda: {"time": "now"})
    monkeypatch.setattr(vision, "phase_report", lambda s, v, r, out: {"pi": {"factor": 1.0}})
    vision.run(settings, {"vision": {**VCFG, "phases": ["report"]}}, tmp_path)
    real_write = Path.write_text

    def torn(self, text, *a, **kw):                 # the disk fills up halfway through the next results write
        if not self.name.startswith("vision_results"):
            return real_write(self, text, *a, **kw)
        real_write(self, text[:len(text) // 2], *a, **kw)
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", torn)
    with pytest.raises(OSError, match="disk full"):
        vision.run(settings, {"vision": {**VCFG, "phases": ["report"]}}, tmp_path)
    monkeypatch.setattr(Path, "write_text", real_write)
    assert json.loads((tmp_path / "vision_results.json").read_text(encoding="utf-8"))["report"]["pi"] == {"factor": 1.0}


def test_a_model_error_lets_its_phase_continue(monkeypatch, tmp_path):
    speed = tmp_path / "data" / "speed"
    speed.mkdir(parents=True)
    np.save(speed / "frame.npy", np.zeros((480, 640, 3), np.uint8))
    np.save(speed / "face.npy", np.zeros((96, 96, 3), np.uint8))
    for key in ("deepface", "mini_xception"):
        _touch(tmp_path / "models" / CLASSIFIERS[key].file.name)

    def flaky(job, timeout_s=600):
        if job["key"] == "deepface":
            raise OSError("cannot start the worker")
        return {"latency": _lat(1.0), "infer_latency": None, "error": None}

    monkeypatch.setattr(vision, "measure", flaky)
    monkeypatch.setattr(vision, "count_params", lambda path: 7)
    r = vision.phase_speed(_tmp_settings(tmp_path), {**VCFG, "classifiers": ["deepface", "mini_xception"], "detectors": [],
                                                     "person": []}, {}, tmp_path)
    assert [x["error"] for x in r["classifiers"]["deepface"]["runs"]] == ["OSError: cannot start the worker"] * 2
    assert [x["latency"]["p50_ms"] for x in r["classifiers"]["mini_xception"]["runs"]] == [1.0, 1.0]


def test_each_phase_records_the_settings_it_read(monkeypatch, tmp_path, settings):
    monkeypatch.setattr(vision, "conditions", lambda: {"time": "now"})
    monkeypatch.setattr(vision, "phase_speed", lambda s, v, r, out: {})
    monkeypatch.setattr(vision, "phase_report", lambda s, v, r, out: {})
    vcfg = {**VCFG, "phases": ["speed", "report"], "classifiers": ["deepface"], "detectors": ["yunet"],
            "person": ["yolov8n_640"], "e2e": {"max_sides": [320]}}
    vision.run(settings, {"vision": vcfg}, tmp_path)
    data = json.loads((tmp_path / "vision_results.json").read_text(encoding="utf-8"))
    s = data["speed"]["settings"]
    assert s["timing"] == VCFG["timing"] and s["threads"] == [1, 4] and s["detector_sides"] == [320, 640]
    assert (s["classifiers"], s["detectors"], s["person"], s["models_dir"]) == (["deepface"], ["yunet"], ["yolov8n_640"],
                                                                               "models")
    assert "e2e" not in s and "wider" not in s
    assert data["report"]["settings"]["pi"] == VCFG["pi"] and "timing" not in data["report"]["settings"]


def test_cli_routes_bench_vision(monkeypatch, tmp_path):
    from edgewatch import cli
    from edgewatch.bench import report

    calls = []
    monkeypatch.setattr(vision, "run", lambda s, bcfg, out: calls.append((bcfg, out)) or {})
    monkeypatch.setattr(report, "build", lambda *a, **kw: pytest.fail("report.build was called"))
    assert cli.main(["bench", "vision", "--bench", "configs/bench_vision.yaml", "--out", str(tmp_path)]) == 0
    (bcfg, out), = calls
    assert Path(out) == tmp_path and bcfg["vision"]["phases"][0] == "prepare" and bcfg["vision"]["phases"][-1] == "report"


def test_bench_vision_yaml_lists_every_candidate():
    from edgewatch.config import load_yaml

    path = Path(__file__).resolve().parents[1] / "configs" / "bench_vision.yaml"
    assert "replaces that phase's results entirely" in path.read_text(encoding="utf-8")
    v = load_yaml(path)["vision"]
    assert v["phases"] == list(vision.PHASES)
    assert v["classifiers"] == list(CLASSIFIERS) and v["person"] == list(PERSON)
    assert [d for d in v["detectors"] if "@" not in d] == list(DETECTORS) and "yunet_int8@0.5" in v["detectors"]
    assert {"yunet@0.7", "retinaface@0.7"} <= set(v["detectors"])                 # the pair question 1 compares
    assert v["threads"] == [1, 2, 4] and v["detector_sides"] == [320, 640] and v["pi"]["anchor"] == "yolov8n_640"
    rt = v["e2e"]["realtime"]
    pc = rt["person_check"]                                                       # question 2's settings in full
    assert (rt["min_face_px"], pc["model"], pc["every_s"], pc["threads"], pc["opencv_threads"]) == (
        34, "yolov8n_320", 0.5, 1, [1])
    assert pc["configs"] == ["configs/vision/yunet07_ferplus.yaml", "configs/vision/retinaface07_ferplus.yaml"]


# ---------------------------------------------------------------- the phases, on fakes

def _tmp_settings(root: Path) -> Settings:
    return Settings({}, {}, {}, root)


VCFG = {"data_dir": "data", "models_dir": "models", "yolo_dir": "yolo", "threads": [1, 4], "detector_sides": [320, 640],
        "timing": {"warmup": 1}, "accuracy": {"batch": 2}, "wider": {"limit": 5},
        "pi": {"anchor": "yolov8n_640", "anchor_threads": 4, "band": 0.5}}


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 1000)


def test_speed_phase_times_the_real_inputs_and_records_missing_models(monkeypatch, tmp_path):
    speed = tmp_path / "data" / "speed"
    speed.mkdir(parents=True)
    np.save(speed / "frame.npy", np.zeros((480, 640, 3), np.uint8))
    np.save(speed / "face.npy", np.zeros((96, 96, 3), np.uint8))
    for f in (CLASSIFIERS["deepface"].file, *(DETECTORS[k].file for k in ("yunet", "ultraface", "mediapipe"))):
        _touch(tmp_path / "models" / f.name)
    _touch(tmp_path / "yolo" / PERSON["yolov8n_640"].name)
    jobs = []

    def fake_measure(job, timeout_s=600):
        jobs.append(job)
        infer = {"person": _lat(8.0), "onnx": _lat(6.0)}.get(job["what"])
        return {"latency": _lat(10.0), "infer_latency": infer, "rss_load_mb": 1.0, "rss_peak_mb": 2.0, "error": None}

    monkeypatch.setattr(vision, "measure", fake_measure)
    monkeypatch.setattr(vision, "count_params", lambda path: 7)
    vcfg = {**VCFG, "classifiers": ["deepface", "mobilenetv3_small"], "person": ["yolov8n_640", "yolov8n_320"],
            "detectors": ["yunet", "yunet@0.5", "ultraface", "mediapipe"]}
    r = vision.phase_speed(_tmp_settings(tmp_path), vcfg, {}, tmp_path)

    def by(what):
        return [(j["key"], j["max_side"], j["threads"]) for j in jobs if j["what"] == what]

    assert by("classifier") == [("deepface", None, 1), ("deepface", None, 4)]
    assert by("detector") == [("yunet", 320, 1), ("yunet", 320, 4), ("yunet", 640, 1), ("yunet", 640, 4),
                              ("ultraface", None, 1), ("ultraface", None, 4),       # a fixed input: native size only
                              ("mediapipe", 320, None), ("mediapipe", 640, None)]   # threads not settable
    assert by("person") == [("yolov8n_640", None, 1), ("yolov8n_640", None, 4)]
    # the anchor: a raw onnx job on the Ultralytics export at 4 threads, with ONNX Runtime's defaults (spinning on)
    anchor_job, = [j for j in jobs if j["what"] == "onnx"]
    assert (anchor_job["key"], anchor_job["threads"]) == ("yolov8n_640", 4)
    assert anchor_job["path"] == str(tmp_path / "yolo" / PERSON["yolov8n_640"].name)
    assert all(j["input_npy"] == str(speed / ("face.npy" if j["what"] == "classifier" else "frame.npy")) for j in jobs
               if j["what"] != "onnx")
    assert r["classifiers"]["mobilenetv3_small"] == {"missing": CLASSIFIERS["mobilenetv3_small"].file.how}
    assert r["person"]["yolov8n_320"] == {"missing": PERSON["yolov8n_320"].how}
    a = r["anchor"]
    assert (a["key"], a["threads"], a["infer_p50_ms"]) == ("yolov8n_640", 4, 6.0)   # the factor's denominator
    assert a["spin_off_p50_ms"] == 8.0            # the person run's 4-thread session.run (OrtDetector, spinning off)
    d = r["detectors"]["ultraface"]
    assert (d["precision"], d["runtime"], d["params"], d["file_mb"]) == ("fp32", "ort", 7, 0.001)
    assert len(d["runs"]) == 2 and d["runs"][0]["latency"]["p50_ms"] == 10.0 and "yunet@0.5" not in r["detectors"]


def test_speed_phase_without_inputs_is_not_run(tmp_path):
    r = vision.phase_speed(_tmp_settings(tmp_path), {**VCFG, "classifiers": [], "detectors": [], "person": []}, {}, tmp_path)
    assert "prepare" in r["not_run"]


def test_detectors_phase_evaluates_threshold_variants_at_each_size(monkeypatch, tmp_path):
    wider = tmp_path / "data" / "wider"
    (wider / "WIDER_val" / "images").mkdir(parents=True)
    (wider / "wider_face_split").mkdir()
    (wider / "wider_face_split" / "wider_face_val_bbx_gt.txt").write_text("0--Parade/a.jpg\n1\n10 10 20 20 0 0 0 0 0 0\n")
    for key in ("yunet_int8", "ultraface"):
        _touch(tmp_path / "models" / DETECTORS[key].file.name)
    made, evaluated = [], []

    class Det:
        def __init__(self, ecfg):
            self.score_threshold = ecfg.get("score_threshold", 0.9)     # each detector knows the threshold it uses
            self.scale = 1.0 if ecfg.get("detect_max_side") == 640 else 0.5

        def input_scale(self, h, w):
            return self.scale

    monkeypatch.setattr(vision, "make_detector", lambda ecfg, d: made.append(dict(ecfg)) or Det(ecfg))
    monkeypatch.setattr(vision, "evaluate_detector", lambda det, images, gt, limit=None, min_px=None:
                        evaluated.append((len(gt), limit, min_px))
                        or {"images": 1, "faces": 1, "bins": {}, "fp_per_image": 0.0, "ms_p50": 1.0})
    vcfg = {**VCFG, "detectors": ["yunet_int8", "yunet_int8@0.5", "ultraface", "retinaface"],
            "wider": {"limit": 5, "min_face_px": 34}}
    r = vision.phase_detectors(_tmp_settings(tmp_path), vcfg, {}, tmp_path)
    assert [(x["detector"], x.get("max_side"), x.get("threshold")) for x in r["runs"]] == [
        ("yunet_int8", 320, None), ("yunet_int8", 640, None), ("yunet_int8@0.5", 320, 0.5), ("yunet_int8@0.5", 640, 0.5),
        ("ultraface", None, None), ("retinaface", None, None)]
    assert r["runs"][-1]["missing"] and r["runs"][0]["fp_per_image"] == 0.0
    assert [m.get("score_threshold") for m in made] == [None, None, 0.5, 0.5, None]
    assert [x["score_threshold"] for x in r["runs"][:5]] == [0.9, 0.9, 0.5, 0.5, 0.9]   # the one each run used
    section = _sections(render({"detectors": r}))["4. Face detectors"]
    rows = _table(section, "| Detector | Detect size | Score threshold |")
    assert [row[2] for row in rows[:5]] == ["0.9", "0.9", "0.5", "0.5", "0.9"] and rows[5][2] == "–"
    assert made[0]["detect_max_side"] == 320 and made[0]["detector_threads"] == 4
    # min_face_px 34 in IRO's 640x480 frame, in the pixels each detector reads: 17 at 320, 34 at 640
    assert evaluated == [(1, 5, 17.0), (1, 5, 34.0), (1, 5, 17.0), (1, 5, 34.0), (1, 5, 17.0)]
    assert r["min_face_px"] == 34 and len(r["face_widths"]) == 12


def test_report_shows_recall_by_wider_attribute_for_the_faces_the_pipeline_keeps():
    groups = {"all": (10, 0.8), "clean": (5, 0.9), "pose_atypical": (2, 0.5), "occlusion_partial": (0, None),
              "occlusion_heavy": (1, 0.0), "illumination_extreme": (1, 1.0), "blur_heavy": (1, 0.0),
              "expression_exaggerated": (0, None)}
    run = {"detector": "yunet", "key": "yunet", "threshold": None, "max_side": 320, "images": 1, "faces": 10, "bins": {},
           "fp_per_image": 0.1, "ms_p50": 1.0, "score_threshold": 0.7, "attributes_min_px": 17.0,
           "attributes": {k: {"n": n, "recall": rec} for k, (n, rec) in groups.items()}}
    section = _sections(render({"detectors": {"runs": [run], "images_total": 1, "min_face_px": 34}}))["4. Face detectors"]
    assert "34 px" in section
    row, = _table(section, "| All kept |")
    assert row[:4] == ["D1 yunet", "320 px", "0.7", "17"]
    assert row[4:] == ["80.0% (10)", "90.0% (5)", "50.0% (2)", "–", "0.0% (1)", "100.0% (1)", "0.0% (1)", "–"]


def test_detectors_phase_without_wider_still_gives_face_widths(tmp_path):
    r = vision.phase_detectors(_tmp_settings(tmp_path), {**VCFG, "detectors": ["yunet"]}, {}, tmp_path)
    assert "prepare" in r["not_run"] and len(r["face_widths"]) == 12


def test_accuracy_phase_scores_private_test_rows_in_batches(monkeypatch, tmp_path):
    (tmp_path / "data").mkdir()
    usage = np.array(["Training"] * 3 + ["PrivateTest"] * 5 + ["PublicTest"] * 2)
    pixels = np.repeat(np.arange(10, dtype=np.uint8), 48 * 48).reshape(10, 48, 48)      # row i is all i
    np.savez(tmp_path / "data" / "fer2013.npz", pixels=pixels, fer_label=np.zeros(10, np.int8), usage=usage,
             ferplus_label=np.zeros(10, np.int8))                                        # FER2013 angry, FER+ neutral
    _touch(tmp_path / "models" / CLASSIFIERS["deepface"].file.name)
    _touch(tmp_path / "models" / CLASSIFIERS["ferplus_vgg13"].file.name)
    batches, threads = [], []

    class AlwaysAngry:
        labels = EMOTIONS

        def predict(self, crops):
            batches.append([(c.shape, int(c[0, 0, 0])) for c in crops])
            p = np.zeros((len(crops), len(self.labels)))
            p[:, self.labels.index("angry")] = 1.0
            return p

    class EightClasses(AlwaysAngry):
        labels = CLASSIFIERS["ferplus_vgg13"].labels

    def fake(key, d, t=1):
        threads.append(t)
        return EightClasses() if key == "ferplus_vgg13" else AlwaysAngry()

    monkeypatch.setattr(vision, "classifier_for", fake)
    vcfg = {**VCFG, "classifiers": ["deepface", "hsemotion_b0", "ferplus_vgg13"]}
    r = vision.phase_accuracy(_tmp_settings(tmp_path), vcfg, {}, tmp_path)
    crop = (48, 48, 3)
    assert batches[:3] == [[(crop, 3), (crop, 4)], [(crop, 5), (crop, 6)], [(crop, 7)]]   # PrivateTest only, as BGR
    m = r["models"]["deepface"]
    assert r["rows"] == 5 and m["fer2013"]["accuracy"] == 1.0 and (m["ferplus"]["n"], m["ferplus"]["accuracy"]) == (5, 0.0)
    assert r["models"]["hsemotion_b0"] == {"missing": vision.INSTALL} and threads == [4, 4]
    eight = r["models"]["ferplus_vgg13"]
    assert "ferplus8" not in m and (eight["ferplus"]["n"], len(eight["ferplus"]["confusion"])) == (5, 7)   # one basis
    assert (eight["ferplus8"]["n"], len(eight["ferplus8"]["confusion"])) == (5, 8)                         # and its own
    assert r["probs"] == {"file": "accuracy_probs.npz", "models": ["deepface", "ferplus_vgg13"]}
    with np.load(tmp_path / "accuracy_probs.npz") as z:      # kept, so a later metric change never reads PrivateTest
        assert z["rows"].tolist() == [3, 4, 5, 6, 7] and z["deepface"].shape == (5, 7) and z["ferplus_vgg13"].shape == (5, 8)
        assert tuple(z["deepface.labels"]) == EMOTIONS and tuple(z["ferplus_vgg13.labels"]) == eight_labels()


def eight_labels():
    return CLASSIFIERS["ferplus_vgg13"].labels


def test_person_phase_reads_the_first_image_of_each_sample(monkeypatch, tmp_path):
    demo = tmp_path / "data" / "demo"
    (demo / "frames").mkdir(parents=True)
    for name, side in (("a", 8), ("b", 9), ("c", 10), ("d", 10)):
        cv2.imwrite(str(demo / "frames" / f"{name}.jpg"), np.zeros((side, side, 3), np.uint8))
    (demo / "samples.jsonl").write_text('# a comment line\n{"id": "one", "images": ["frames/a.jpg"]}\n'
                                        '{"id": "three", "images": ["frames/b.jpg", "frames/c.jpg", "frames/d.jpg"]}\n')
    _touch(tmp_path / "yolo" / PERSON["yolov8n_320"].name)
    seen = []

    class OnePerson:
        def __init__(self, path, threads=None, **kw):
            pass

        def detect(self, img):
            seen.append(img.shape)
            return type("R", (), {"detections": [type("D", (), {"label": "person"})()]})()

    monkeypatch.setattr(vision, "OrtDetector", OnePerson)
    r = vision.phase_person(_tmp_settings(tmp_path), {**VCFG, "person": ["yolov8n_320", "yolov8n_640"]}, {}, tmp_path)
    assert r["models"]["yolov8n_320"] == {"n": 2, "found": 2, "recall": 1.0} and seen == [(8, 8, 3), (9, 9, 3)]
    assert r["models"]["yolov8n_640"] == {"missing": PERSON["yolov8n_640"].how} and r["published"] == PUBLISHED


def test_e2e_phase_runs_configs_clips_sides_and_the_person_check(monkeypatch, tmp_path, settings):
    clip = tmp_path / "faces.mp4"
    _touch(clip)
    _touch(tmp_path / "yolo" / PERSON["yolov8n_320"].name)
    calls = []

    def fake_run(config, clip, root, out_dir, max_side=320, person=None, person_every_s=0.5):
        calls.append((Path(config).name, max_side, person and Path(person).name))
        return {"frames": 10, "fps": 5.0, "config": "overwritten"}

    monkeypatch.setattr(vision, "needed", lambda ecfg: [])
    monkeypatch.setattr(vision, "run_pipeline", fake_run)
    vcfg = {**VCFG, "yolo_dir": str(tmp_path / "yolo"), "e2e": {
        "configs": ["configs/emotion.yaml", "configs/vision/yunet_mobilefacenet.yaml"],
        "clips": [str(clip), str(tmp_path / "none.mp4")], "max_sides": [320, 640],
        "person_check": {"configs": ["configs/emotion.yaml"], "model": "yolov8n_320", "every_s": 0.5}}}
    r = vision.phase_e2e(settings, vcfg, {}, tmp_path)
    assert calls == [("emotion.yaml", 320, None), ("emotion.yaml", 640, None), ("yunet_mobilefacenet.yaml", 320, None),
                     ("yunet_mobilefacenet.yaml", 640, None), ("emotion.yaml", 320, "yolov8n_320.onnx"),
                     ("emotion.yaml", 640, "yolov8n_320.onnx")]
    first, check = r["runs"][0], r["runs"][4]
    assert (first["config"], first["person"], first["frames"]) == ("configs/emotion.yaml", None, 10)
    assert (check["person"], check["every_s"]) == ("yolov8n_320", 0.5)
    missing = [x for x in r["runs"] if "missing" in x]
    assert len(missing) == 6 and all("none.mp4" in x["missing"] for x in missing)


def test_e2e_phase_adds_real_time_rows_at_each_opencv_thread_count(monkeypatch, tmp_path, settings):
    clip = tmp_path / "faces.mp4"
    _touch(clip)
    calls = []

    def fake_run(config, clip, root, out_dir, max_side=320, person=None, person_every_s=0.5, realtime=False,
                 opencv_threads=None, min_face_px=None):
        calls.append((Path(config).stem, max_side, realtime, opencv_threads, min_face_px, Path(out_dir).name))
        return {"frames": 10, "fps": 5.0, "realtime": realtime}

    monkeypatch.setattr(vision, "needed", lambda ecfg: [])
    monkeypatch.setattr(vision, "run_pipeline", fake_run)
    vcfg = {**VCFG, "e2e": {"configs": ["configs/emotion.yaml"], "clips": [str(clip)], "max_sides": [320],
                            "realtime": {"configs": ["configs/vision/yunet07_ferplus.yaml",
                                                     "configs/vision/ultraface_mini_xception.yaml"],
                                         "opencv_threads": [1, 2], "min_face_px": 34, "max_side": 320}}}
    r = vision.phase_e2e(settings, vcfg, {}, tmp_path)
    assert calls == [("emotion", 320, False, None, None, "emotion-faces-320"),
                     ("yunet07_ferplus", 320, True, 1, 34, "yunet07_ferplus-faces-320-realtime-1t"),
                     ("yunet07_ferplus", 320, True, 2, 34, "yunet07_ferplus-faces-320-realtime-2t"),
                     ("ultraface_mini_xception", None, True, 1, 34, "ultraface_mini_xception-faces-native-realtime-1t"),
                     ("ultraface_mini_xception", None, True, 2, 34, "ultraface_mini_xception-faces-native-realtime-2t")]
    assert [(x["realtime"], x.get("opencv_threads"), x.get("min_face_px")) for x in r["runs"]] == [
        (False, None, None), (True, 1, 34), (True, 2, 34), (True, 1, 34), (True, 2, 34)]


def test_e2e_phase_runs_question_2s_settings_in_real_time_with_the_person_check(monkeypatch, tmp_path, settings):
    clip = tmp_path / "faces.mp4"
    _touch(clip)
    _touch(tmp_path / "yolo" / PERSON["yolov8n_320"].name)
    calls = []

    def fake_run(config, clip, root, out_dir, max_side=320, person=None, person_every_s=0.5, realtime=False,
                 opencv_threads=None, min_face_px=None, person_threads=2):
        calls.append((Path(config).stem, max_side, realtime, opencv_threads, min_face_px, person and Path(person).name,
                      person_every_s, person_threads, Path(out_dir).name))
        return {"frames": 10, "fps": 5.0, "person": str(person), "person_threads": person_threads}

    monkeypatch.setattr(vision, "needed", lambda ecfg: [])
    monkeypatch.setattr(vision, "run_pipeline", fake_run)
    rt = {"configs": ["configs/vision/yunet07_ferplus.yaml"], "opencv_threads": [1, 2], "min_face_px": 34,
          "max_side": 320, "person_check": {"configs": ["configs/vision/yunet07_ferplus.yaml"], "model": "yolov8n_320",
                                            "every_s": 0.5, "threads": 1, "opencv_threads": [1]}}
    vcfg = {**VCFG, "yolo_dir": str(tmp_path / "yolo"),
            "e2e": {"configs": [], "clips": [str(clip)], "max_sides": [320], "realtime": rt}}
    r = vision.phase_e2e(settings, vcfg, {}, tmp_path)
    # the proposal in full: 1 OpenCV thread, faces from 34 px, and YOLOv8n-320 twice a second on 1 thread
    assert calls[2:] == [("yunet07_ferplus", 320, True, 1, 34, PERSON["yolov8n_320"].name, 0.5, 1,
                          "yunet07_ferplus-faces-320-realtime-1t-person")]
    assert [(c[5], c[7]) for c in calls[:2]] == [(None, 2), (None, 2)]           # the rows without it, as before
    row = r["runs"][2]
    assert (row["realtime"], row["opencv_threads"], row["min_face_px"]) == (True, 1, 34)
    assert (row["person"], row["every_s"], row["person_threads"]) == ("yolov8n_320", 0.5, 1)
    calls.clear()
    del rt["person_check"]["threads"]                 # no thread count given: run_pipeline's own, as recorded
    r = vision.phase_e2e(settings, vcfg, {}, tmp_path)
    assert calls[2][7] == 2 and r["runs"][2]["person_threads"] == 2
    (tmp_path / "yolo" / PERSON["yolov8n_320"].name).unlink()
    assert "missing" in vision.phase_e2e(settings, vcfg, {}, tmp_path)["runs"][2]     # no YOLOv8n file: said, not run


def test_report_shows_real_time_rows_in_their_own_table():
    base = {"config": "configs/vision/yunet07_ferplus.yaml", "clip": "data/faces_640x480.mp4", "max_side": 320,
            "person": None, "every_s": None, "detector_ms": {"p50": 8.0}, "emotion_ms": {"p50": 2.0}, "person_ms": [],
            "loop": {"on_ac": True, "other_cpu_pct": 3.0}}
    check = {"person": "yolov8n_320", "every_s": 0.5, "person_threads": 1, "person_ms": [40.0, 44.0, 42.0]}
    runs = [{**base, "realtime": False, "frames": 100, "fps": 80.0, "ms_per_frame": 12.5, "cpu_pct_mean": 130.0},
            {**base, **check, "realtime": True, "opencv_threads": 1, "min_face_px": 34, "frames": 410, "dropped": 25,
             "wall_s": 14.5, "cpu_s": 8.7, "fps": 28.3, "ms_per_frame": 35.4, "cpu_pct_mean": 59.0},
            {**base, "realtime": True, "opencv_threads": 1, "min_face_px": 34, "frames": 420, "dropped": 15,
             "wall_s": 14.5, "cpu_s": 7.25, "fps": 29.0, "ms_per_frame": 34.5, "cpu_pct_mean": 49.0}]
    md = render({"e2e": {"runs": runs}})
    assert len(_table(md, "| Config | Clip | Detect max side | Person check |")) == 1    # throughput rows only
    # 7.25 s of CPU over 14.5 s is 50% of one core; over the clip's 435 frames, read or skipped, 16.67 ms a frame.
    # With the check: 60% and 20.00 ms, beside the same settings without it.
    assert _table(md, "| OpenCV threads |") == [
        ["yunet07_ferplus", "faces_640x480", "320 px", "1", "34", "–", "420", "15", "50", "16.67", "8.00", "2.00", "–",
         "–"],
        ["yunet07_ferplus", "faces_640x480", "320 px", "1", "34", "yolov8n_320 every 0.5 s, 1 thread", "410", "25", "60",
         "20.00", "8.00", "2.00", "42.00", "–"]]
    assert "in the pipeline's own thread" in md


def test_e2e_runs_fixed_input_detectors_once_at_their_native_size(monkeypatch, tmp_path, settings):
    clip = tmp_path / "faces.mp4"
    _touch(clip)
    calls = []

    def fake_run(config, clip, root, out_dir, max_side=320, person=None, person_every_s=0.5):
        calls.append((Path(config).stem, max_side, Path(out_dir).name))
        return {"frames": 10, "fps": 5.0, "ms_per_frame": 2.0}

    monkeypatch.setattr(vision, "needed", lambda ecfg: [])
    monkeypatch.setattr(vision, "run_pipeline", fake_run)
    vcfg = {**VCFG, "e2e": {"configs": ["configs/vision/ultraface_mini_xception.yaml",
                                        "configs/vision/yoloface_mobilenetv3_small.yaml",
                                        "configs/vision/retinaface_hsemotion.yaml"],
                            "clips": [str(clip)], "max_sides": [320, 640]}}
    r = vision.phase_e2e(settings, vcfg, {}, tmp_path)
    assert calls == [("ultraface_mini_xception", None, "ultraface_mini_xception-faces-native"),
                     ("yoloface_mobilenetv3_small", None, "yoloface_mobilenetv3_small-faces-native"),
                     ("retinaface_hsemotion", 320, "retinaface_hsemotion-faces-320"),
                     ("retinaface_hsemotion", 640, "retinaface_hsemotion-faces-640")]
    rows = {(row[0], row[2]) for row in _table(render({"e2e": r}), "| Config | Clip |")}
    assert ("ultraface_mini_xception", "native") in rows and ("retinaface_hsemotion", "320 px") in rows


def test_report_phase_applies_the_4_thread_factor_to_every_thread_count(settings, tmp_path):
    results = {"speed": {"classifiers": {
        "mini_xception": {"precision": "fp32", "runtime": "ort", "runs": [_run(1, 2.0), _run(4, 1.0)]},
        "mini_xception_int8": {"precision": "int8", "runtime": "ort", "runs": [_run(1, 1.0)]},
        "mobilenetv3_small": {"missing": "train it"}},
        "detectors": {"yunet": {"precision": "fp32", "runtime": "opencv", "runs": [_run(2, 5.0, max_side=320)]}},
        "person": {}, "anchor": {"key": "yolov8n_640", "threads": 4, "infer_p50_ms": 66.23, "spin_off_p50_ms": 97.5}}}
    r = vision.phase_report(settings, VCFG, results, tmp_path)
    factor = 198.69 / 66.23
    assert r["pi"]["factor"] == pytest.approx(factor) and r["pi"]["anchor_ms"] == 66.23
    assert r["pi"]["anchor_spin_off_ms"] == 97.5
    runs = results["speed"]["classifiers"]["mini_xception"]["runs"]
    assert runs[0]["pi"]["ms"] == pytest.approx(2.0 * factor) and runs[1]["pi"]["ms"] == pytest.approx(factor)
    assert runs[0]["pi"]["low"] == pytest.approx(factor) and runs[0]["pi"]["high"] == pytest.approx(3.0 * factor)
    assert results["speed"]["classifiers"]["mini_xception_int8"]["runs"][0]["pi"] is None
    assert results["speed"]["detectors"]["yunet"]["runs"][0]["pi"] is None
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "anchored at 4 threads" in md and f"{factor:.2f}" in md
    method = _sections(md)["8. How the Pi estimates were made"]
    assert "ONNX Runtime's default settings (spinning on)" in method and "66.23" in method
    spin_off = next(line for line in method.splitlines() if "97.50" in line)
    assert "spinning off" in spin_off and "not used for the factor" in spin_off and "flagged" not in method
    results["speed"]["anchor"]["loop"] = {"on_ac": False, "other_cpu_pct": 2.0}
    vision.phase_report(settings, VCFG, results, tmp_path)
    method = _sections((tmp_path / "report.md").read_text(encoding="utf-8"))["8. How the Pi estimates were made"]
    assert "The anchor's own timing is flagged (battery)" in method


def test_prepare_phase_skips_what_is_present_and_records_what_is_not(monkeypatch, tmp_path):
    data, models = tmp_path / "data", tmp_path / "models"
    np.savez(_mkdir(data) / "fer2013.npz", pixels=np.zeros((1, 48, 48), np.uint8), fer_label=np.zeros(1, np.int8),
             usage=np.array(["PrivateTest"]), ferplus_label=np.zeros(1, np.int8))
    clip = data / "clips" / "faces_640x480.mp4"
    _mkdir(clip.parent)
    w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(2):
        w.write(np.zeros((480, 640, 3), np.uint8))
    w.release()
    np.save(_mkdir(data / "speed") / "frame.npy", np.zeros((480, 640, 3), np.uint8))
    np.save(data / "speed" / "face.npy", np.zeros((96, 96, 3), np.uint8))
    _touch(models / CLASSIFIERS["mini_xception"].file.name)          # built here; its int8 copy is not
    monkeypatch.setattr(vision, "CLIP_SOURCES", {"faces_640x480.mp4": ["faces.mp4"], "eldercare_640x480.mp4": ["no.mp4"]})
    monkeypatch.setattr(vision, "fetch", lambda f, d: Path(d) / f.name)
    for name in ("prepare_fer", "make_clip_640x480", "speed_inputs"):
        monkeypatch.setattr(vision, name, lambda *a, _n=name: pytest.fail(f"{_n} re-made a present input"))

    def offline(data_dir):
        raise RuntimeError("offline")

    monkeypatch.setattr(vision, "prepare_wider", offline)
    vcfg = {**VCFG, "classifiers": ["deepface", "mini_xception", "mini_xception_int8"], "detectors": ["yunet", "yunet@0.5"],
            "person": ["yolov8n_320"]}
    r = vision.phase_prepare(_tmp_settings(tmp_path), vcfg, {}, tmp_path)
    assert r["files"]["deepface"] == {"file": CLASSIFIERS["deepface"].file.name}
    assert r["files"]["mini_xception"] == {"file": "mini_xception.onnx"} and "yunet@0.5" not in r["files"]
    assert r["files"]["yunet"] == {"file": DETECTORS["yunet"].file.name}
    assert r["files"]["mini_xception_int8"] == {"missing": CLASSIFIERS["mini_xception_int8"].file.how}
    assert r["files"]["yolov8n_320"] == {"missing": PERSON["yolov8n_320"].how}
    assert r["fer"]["skipped"] and r["speed_inputs"]["skipped"] and r["clips"]["faces_640x480.mp4"]["skipped"]
    assert r["wider"] == {"error": "RuntimeError: offline"} and "no.mp4" in r["clips"]["eldercare_640x480.mp4"]["missing"]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
