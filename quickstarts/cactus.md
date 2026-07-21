# Cactus

The complete hybrid experience is native — one command, probe and cloud
handoff built into the engine:

```bash
cactus run Cactus-Compute/gemma-4-e2b-it-hybrid
```

Useful flags: `--bits 1|2|3|4` (CQ quantization, default 4),
`--confidence-threshold 0.85`, `--no-cloud-handoff`, `--thinking`,
`--backend metal` on Apple Silicon.

The engine scores every local answer with the native probe and streams a cloud
replacement when confidence falls below the threshold. Nothing from this repo
is required; `conformance/check_endpoint.py` does not apply (Cactus's chat REPL
is not an HTTP server).

Status: **available now** — the probe ships inside the Cactus bundle
(`handoff_probe.bin`; see `integrations/cactus/`).
