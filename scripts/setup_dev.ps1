# Development setup on Windows: venv, CPU detector, prebuilt llama.cpp, the demo data set.
# No Hailo and no Picamera2 here: the pipeline uses the OpenCV detector and video files or a webcam.
#
# Managed (e.g. university) Windows machines may block unsigned executables: on the machine this
# project was written on, llama-server.exe and pip's edgewatch.exe launcher were refused with
# "Access is denied". Use `python -m edgewatch`, and run VLMs on the Pi (or ask IT to allow them).
param([string]$LlamaTag = "b12138", [switch]$SkipLlama)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -e ".[cv,dev]"

if (-not $SkipLlama) {
    $zip = "llama-$LlamaTag-bin-win-cpu-x64.zip"
    Invoke-WebRequest "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag/$zip" -OutFile "bin\$zip"
    Expand-Archive "bin\$zip" -DestinationPath bin -Force
    Remove-Item "bin\$zip"
    try { & .\bin\llama-server.exe --version } catch { Write-Warning "llama-server.exe cannot run here: $($_.Exception.Message)" }
}

.\.venv\Scripts\python -m edgewatch models download-onnx yolov8n
.\.venv\Scripts\python -m edgewatch models download smolvlm-256m
$demo = Join-Path $HOME "Downloads\VisionLearning_Project.mp4"
if (Test-Path $demo) { .\.venv\Scripts\python -m edgewatch demo-set --video $demo }
.\.venv\Scripts\python -m edgewatch doctor
