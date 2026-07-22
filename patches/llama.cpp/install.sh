#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/upstream-from-patches/build/bin/llama-server"

if [ ! -x "$BIN" ]; then
    if [ -e "$HERE/upstream-from-patches" ]; then
        echo "error: $HERE/upstream-from-patches exists but the server is not built;" >&2
        echo "       remove that directory and re-run to rebuild." >&2
        exit 1
    fi
    "$HERE/apply.sh"
fi

if [ -n "${VIRTUAL_ENV:-}" ]; then
    DEST="$VIRTUAL_ENV/bin"
else
    DEST="$HOME/.local/bin"
    mkdir -p "$DEST"
fi

ln -sf "$BIN" "$DEST/llama-server"
echo "installed: $DEST/llama-server -> $BIN"

case ":$PATH:" in
    *":$DEST:"*) echo "run: llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF:Q4_K_M --jinja" ;;
    *) echo "note: add $DEST to PATH, then run the official llama-server command" ;;
esac
