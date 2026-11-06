#!/usr/bin/env bash
# Build llama.cpp at the pinned tag (configs/models.yaml: llamacpp.version) into ./bin.
# On a Raspberry Pi 5 this compiles for the Cortex-A76 (GGML_NATIVE) with Arm KleidiAI kernels,
# which speed up Q4_0 matmuls; set KLEIDIAI=0 if your toolchain rejects them.
# Usage: scripts/build_llamacpp.sh [tag]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-$(sed -n 's/^ *version: *\(b[0-9]*\).*/\1/p' "$ROOT/configs/models.yaml" | head -1)}"
TAG="${TAG:-b12138}"
SRC="$ROOT/third_party/llama.cpp"

if [ ! -d "$SRC/.git" ]; then
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" fetch --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG"
git -C "$SRC" checkout --quiet "$TAG"

EXTRA=()
if [ "$(uname -m)" = "aarch64" ] && [ "${KLEIDIAI:-1}" = "1" ]; then
  EXTRA+=(-DGGML_CPU_KLEIDIAI=ON)
fi
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF "${EXTRA[@]}"
cmake --build "$SRC/build" -j"$(nproc)" --target llama-server llama-mtmd-cli llama-quantize llama-bench

mkdir -p "$ROOT/bin"
cp -a "$SRC/build/bin/." "$ROOT/bin/"
"$ROOT/bin/llama-server" --version
echo "llama.cpp $TAG -> $ROOT/bin"
