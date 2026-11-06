"""Whole pipeline on the demo's fall clip (CPU detector, no VLM, fake OpenJev). Skipped without local data."""
from pathlib import Path

import pytest

from edgewatch.pipeline import Pipeline
from edgewatch.util import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "data" / "demo" / "clips" / "fall.mp4"
ONNX = ROOT / "models" / "yolo" / "yolov8n.onnx"


@pytest.mark.skipif(not (CLIP.exists() and ONNX.exists()),
                    reason="run `python -m edgewatch demo-set` and `models download-onnx` first")
def test_fall_clip_end_to_end(settings, fake_openjev, tmp_path):
    cfg = settings.pipeline
    cfg["openjev"]["base_url"] = fake_openjev.url
    cfg["semantic"]["vlm"] = "none"
    cfg["semantic"]["recheck_every_s"] = 0
    cfg["camera"]["realtime_files"] = False
    cfg["detector"]["backend"] = "opencv"
    p = Pipeline(settings, source=str(CLIP), run_dir=tmp_path)
    summary = p.run(drain_timeout_s=60)
    events = read_jsonl(tmp_path / "events.jsonl")
    descents = [e for e in events if e["type"] == "descent"]
    assert len(descents) == 1
    assert descents[0]["t"] == pytest.approx(11.6, abs=0.3)            # truth: on the floor at 11.60 s
    assert descents[0]["details"]["duration_s"] == pytest.approx(0.70, abs=0.15)
    analyses = read_jsonl(tmp_path / "analyses.jsonl")
    assert any(a["event"]["type"] == "descent" and a["decision"] for a in analyses)
    assert "0." in fake_openjev.calls[0]["state"] and "standing height" in fake_openjev.calls[0]["state"]
    assert summary["incidents"], "a descent must open an incident"
