#!/usr/bin/env bash
# A one-minute check that the benchmark runs on IRO: one model of each kind at 1 thread, short loops, no camera.
cd ~/pi_prithiveen/vision-bench/edgewatch
exec ../.venv/bin/python -m edgewatch bench vision --bench configs/bench_vision.yaml --out runs/smoke-2026-11-13 \
  --bench-set "vision.phases=[speed]" --bench-set "vision.classifiers=[ferplus]" \
  --bench-set "vision.detectors=[yunet,mediapipe]" --bench-set "vision.person=[yolov8n_320]" \
  --bench-set "vision.threads=[1]" --bench-set "vision.detector_sides=[320]" \
  --bench-set "vision.timing.warmup=5" --bench-set "vision.timing.min_runs=20" \
  --bench-set "vision.timing.min_seconds=1" --bench-set "vision.timing.max_seconds=5"
