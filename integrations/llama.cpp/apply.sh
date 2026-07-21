#!/usr/bin/env bash
# Recreate the gemma-4-e2b-it-hybrid llama.cpp fork from the pinned upstream tag
# and the patch series in ./patches, then build it.
#
# Usage: ./apply.sh [target-dir]   (default: ./upstream-from-patches)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PIN="$(cat "$HERE/PIN")"
TARGET="${1:-$HERE/upstream-from-patches}"

if [ -e "$TARGET" ]; then
    echo "error: $TARGET already exists" >&2
    exit 1
fi

echo "== cloning ggml-org/llama.cpp at $PIN"
git clone --depth 1 --branch "$PIN" https://github.com/ggml-org/llama.cpp.git "$TARGET"

cd "$TARGET"
git checkout -b gemma-hybrid

echo "== applying patches"
git am "$HERE"/patches/*.patch

echo "== building (Metal)"
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo "== running the probe test"
./build/bin/test-gemma-4-e2b-it-hybrid-probe

echo "== done: $TARGET"
