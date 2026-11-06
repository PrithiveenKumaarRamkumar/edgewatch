"""report.build on synthetic results, including errors and missing fields."""
import json

from edgewatch.bench.report import build


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_report_all_sections(tmp_path, settings):
    ds = tmp_path / "ds"
    (ds / "frames").mkdir(parents=True)
    (ds / "frames" / "a.jpg").write_bytes(b"\xff\xd8")
    _jsonl(ds / "samples.jsonl", [{"id": "s1", "images": ["frames/a.jpg"], "labels": {"fell": True, "posture": "lying"}}])
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"dataset": str(ds / "samples.jsonl"), "platform": "test"}))
    base = {"model": "smolvlm-256m", "image_side": 512, "quant": "Q8_0", "backend": "llamacpp"}
    _jsonl(run / "vlm_results.jsonl", [
        {**base, "kind": "cold", "sample_id": "s1", "total_ms": 9000, "text": "x"},
        {**base, "kind": "narrate", "rep": 0, "sample_id": "s1", "total_ms": 4000, "ttft_ms": 3000, "gen_tok_s": 12.5,
         "prompt_tokens": 900, "text": "A man lies on the floor."},
        {**base, "kind": "narrate", "rep": 1, "sample_id": "s1", "total_ms": 4100, "error": "HTTPError: boom", "text": ""},
        {**base, "kind": "direct", "rep": 0, "sample_id": "s1", "parsed": True, "total_ms": 5000,
         "answers": {"fell": {"type": "noul", "prediction": True, "p_yes": 1.0}}},
    ])
    _jsonl(run / "vlm_models.jsonl", [{"model": "smolvlm-256m", "image_side": 512, "load_s": 2.5, "rss_peak_mb": 700,
                                      "files_mb": 279, "quant": "Q8_0", "backend": "llamacpp"},
                                     {"model": "qwen3-vl-2b-q4", "image_side": 512, "error": "missing"}])
    _jsonl(run / "openjev_results.jsonl", [
        {"endpoint": "verdict-cpu", "error": "unreachable"},
        {"endpoint": "verdict-cpu", "vlm_model": "smolvlm-256m", "image_side": 512, "state_mode": "vlm", "sample_id": "s1",
         "jev_model": "verdict-1.4", "latency_ms": 120, "input_tokens": 200,
         "answers": {"fell": {"type": "noul", "prediction": True, "p_yes": 0.8},
                     "posture": {"type": "choice", "prediction": "lying", "probabilities": {"lying": 0.7, "sitting": 0.3}}}},
    ])
    _jsonl(run / "replay_results.jsonl", [{"vlm": "none", "clip": "fall", "expect_incident": True, "statuses": ["confirmed"],
                                           "correct": True, "descent_duration_s": 0.67, "truth_descent_s": 0.7,
                                           "time_to_suspect_s": 0.2, "time_to_confirm_s": 1.4, "vlm_ms": {"p50": 0.0},
                                           "openjev_ms": {"p50": 150.0}, "detector_ms": {"p50": 70.0},
                                           "detector_ms_during_vlm": {"p50": float("nan")}}])
    text = build(run, settings).read_text(encoding="utf-8")
    assert "## VLM efficiency" in text and "smolvlm-256m" in text and "12.5" in text
    assert "## VLM answering directly" in text
    assert "## Decision layer" in text and "verdict-1.4" in text
    assert "## End-to-end replay" in text and "0.67" in text
    for csv_name in ("vlm_efficiency.csv", "decision_quality.csv", "replay.csv"):
        assert (run / csv_name).exists()
