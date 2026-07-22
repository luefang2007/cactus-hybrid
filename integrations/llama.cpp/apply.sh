#!/usr/bin/env bash
# Clone upstream llama.cpp at the pinned tag, apply the gemma-4-e2b-it-hybrid
# patch series, build it, and run the golden probe test. Binaries land in
# <target>/build/bin. Rebasing onto a newer tag: bump PIN, re-run this.
#
# Usage: ./apply.sh [target-dir]   (default: ./upstream-from-patches)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PIN="$(cat "$HERE/PIN")"
TARGET="${1:-$HERE/upstream-from-patches}"

if command -v nproc >/dev/null 2>&1; then JOBS="$(nproc)"
elif command -v sysctl >/dev/null 2>&1; then JOBS="$(sysctl -n hw.ncpu)"
else JOBS=4; fi

# Metal on macOS, plain CPU elsewhere.
CMAKE_EXTRA=()
[ "$(uname -s)" = "Darwin" ] && CMAKE_EXTRA=(-DGGML_METAL=ON)

if [ -e "$TARGET" ]; then
    echo "error: $TARGET already exists" >&2
    exit 1
fi

echo "== cloning ggml-org/llama.cpp at $PIN"
git clone --depth 1 --branch "$PIN" https://github.com/ggml-org/llama.cpp.git "$TARGET"

cd "$TARGET"
git checkout -b gemma-hybrid
git -c user.name="cactus-build" -c user.email="build@localhost" am "$HERE"/patches/*.patch

echo "== building (${CMAKE_EXTRA[*]:-CPU}, $JOBS jobs)"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON "${CMAKE_EXTRA[@]}"
cmake --build build --config Release -j "$JOBS" \
    --target llama-server llama-cli llama-quantize test-gemma-4-e2b-it-hybrid-probe

echo "== running the probe golden test"
ctest --test-dir build -R gemma-4-e2b-it-hybrid --output-on-failure

echo "== done: $TARGET (binaries in $TARGET/build/bin)"
