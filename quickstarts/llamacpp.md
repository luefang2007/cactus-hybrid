# llama.cpp

The `gemma-4-e2b-it-hybrid` architecture requires our patch series
(`integrations/llama.cpp/`) until it lands upstream. The command is identical
either way:

```bash
llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF
```

With a patched build, chat-completions responses carry a top-level
`"confidence"` field (final SSE chunk when streaming):

```bash
cactus-hybrid --endpoint http://localhost:8080/v1
```

Building the patched server today:

```bash
cd integrations/llama.cpp
./apply.sh          # clones the pinned upstream tag, applies patches, builds
```

Prebuilt binaries (brew tap / GitHub releases / Docker) are the planned
distribution while the upstream PRs are in review; the patch series is split
to match (arch → probe runtime → server field).

Status: **patch series in this repo**; on unpatched llama.cpp the GGUF fails
to load with "unknown model architecture" (the loader rejects probe tensors
under a stock arch — by design, see `spec/probe.md`).
