# Cactus Hybrid

**Local answers that know when to hand off.** `Cactus-Compute/gemma-4-e2b-it-hybrid` is
a Gemma 4 E2B variant with a built-in handoff probe: every generation comes
with a confidence score, so your app answers locally when it can and escalates
to a big model only when it must.

The probe ships **inside the model**, and every engine runs it with its own
native command.

## 1 · Serve it on your engine

| Engine | Command | Confidence | Status |
|---|---|---|---|
| **Cactus** | `cactus run Cactus-Compute/gemma-4-e2b-it-hybrid` | native field + built-in handoff | ✅ now |
| **Transformers** | `transformers serve Cactus-Compute/gemma-4-e2b-it-hybrid --trust-remote-code` | in-band trailer | 🔧 Python API ✅; serve blocked on a small upstream fix |
| **MLX** | `pip install '.[mlx]'` → `cactus-mlx-server --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx --trust-remote-code` | `confidence` field | ✅ now — single-file server wrapper |
| **vLLM** | `pip install gemma-hybrid-vllm` → `vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid` | `kv_transfer_params.confidence` | 🧪 needs CUDA validation |
| **llama.cpp** | `llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF` | `confidence` field | 🔧 patched build (upstreaming) |
| **Ollama** | `ollama run cactus-compute/gemma-4-e2b-it-hybrid` | not yet transported | ⏳ needs runner + API plumbing |

Details, flags, and caveats: one page per engine in [`quickstarts/`](quickstarts/).

## 2 · Plug it into your app

Your existing OpenAI-compatible client keeps working; the response carries one
new thing — the probe's verdict:

```jsonc
{
  "choices": [{ "message": { "content": "The clause..." } }],
  "confidence": 0.78
}
```

If `confidence < 0.85` (released default), escalate to your cloud model;
otherwise you just saved a cloud call. Engines that can't extend the response
schema append `[[hybrid:confidence=0.7812]]` as the final content line
instead — [`spec/confidence-transport.md`](spec/confidence-transport.md)
defines both transports, and `cactus_hybrid.confidence` parses either in a
few lines.

## 3 · See the full hybrid loop

```bash
pip install .          # or: uv tool install .
cactus-hybrid --endpoint http://localhost:8080/v1
```

```text
You: Explain why this contract clause is risky.
[local · 78%]: The clause creates unlimited liability...
You: Prove this scheduling problem is NP-hard.
[local · 41%]: ~~The problem reduces to...~~
[cloud]: To show NP-hardness, we reduce from 3-SAT...
```

Set `OPENROUTER_API_KEY` for cloud handoff (`--cloud-endpoint` /
`--cloud-model` to use any other OpenAI-compatible provider; `--no-cloud` to
disable).

## Repository map

| Path | What it is |
|---|---|
| [`quickstarts/`](quickstarts/) | one serve page per engine |
| [`spec/`](spec/) | probe contract + confidence transports — integrate any runtime we don't ship |
| [`conformance/`](conformance/) | pytest suite pinning probe math + wire formats; live-endpoint checker |
| [`src/cactus_hybrid/`](src/cactus_hybrid/) | demo client, reference probe implementation, single-file MLX server ([`mlx_server.py`](src/cactus_hybrid/mlx_server.py)) |
| [`integrations/huggingface/`](integrations/huggingface/) | HF model repo source (Transformers remote code, MLX model_file, repo build script) |
| [`integrations/vllm/`](integrations/vllm/) | `gemma-4-e2b-it-hybrid-vllm` plugin package |
| [`integrations/llama.cpp/`](integrations/llama.cpp/) | patch series adding the `gemma-4-e2b-it-hybrid` arch + `confidence` field |
| [`integrations/cactus/`](integrations/cactus/) | native probe files shipped in Cactus bundles |

The integrations shrink as native support lands upstream — the end state for
this repo is quickstarts, spec, and conformance only.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```
