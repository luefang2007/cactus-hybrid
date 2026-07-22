# Cactus Hybrid Demo

Cactus Hybrid combines on-device and cloud inference by training on-device
models to know when to hand off to the cloud.

`Cactus-Compute/gemma-4-e2b-it-hybrid` is a **Gemma 4 E2B** variant with a
built-in handoff probe: every generation comes with a confidence score. Answer
locally when the model is sure, hand off to a big model only when it isn't.

```text
You: What is the capital of France?
[local · 96%]: Paris
You: Prove the halting problem is undecidable.
[local · 79%]: ~~This proof uses proof by contradiction…~~
[cloud]: To show the halting problem is undecidable, we reduce from…
```

The local answer streams with its confidence. When it falls below your
threshold, it's struck through and replaced by the streamed cloud answer.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install .
```

Or with [uv](https://docs.astral.sh/uv/), which manages the environment for you:
`uv run cactus-hybrid --endpoint http://localhost:8080/v1`.

`cactus-hybrid` is a client — it attaches to any OpenAI-compatible endpoint that
serves the model. Serve the model on your engine, then point the client at it.

## Serve the model

| Engine | Command |
|---|---|
| **Cactus** | `cactus run Cactus-Compute/gemma-4-E2B-it` |
| **Transformers** | `transformers serve Cactus-Compute/gemma-4-e2b-it-hybrid --trust-remote-code` |
| **MLX** | `pip install '.[mlx]'` → `cactus-mlx-server --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx --trust-remote-code` |
| **llama.cpp** | `llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF --jinja` |

The probe ships inside the model, so each engine runs it with its native
command. llama.cpp needs a patched build — see
[`integrations/llama.cpp`](integrations/llama.cpp). MLX needs the small server
wrapper shipped here — stock `mlx_lm.server` runs the model but doesn't put
the score on the response (see the MLX note below).

## Run the demo

```bash
cactus-hybrid --endpoint http://localhost:8080/v1
```

Set `OPENROUTER_API_KEY` to enable cloud handoff (or point `--cloud-endpoint` /
`--cloud-model` at any OpenAI-compatible provider). Without a key it runs
local-only.

Flags:

```text
--endpoint URL        local OpenAI-compatible base URL (default localhost:8080/v1)
--threshold 0.85      hand off below this confidence
--no-cloud            never hand off
--prompt "…"          one-shot instead of a chat
```

## Confidence

Each generation carries a `confidence` in `[0, 1]` = `1 − p_wrong`. It arrives
as a top-level `"confidence"` field or, where a server can't add fields, as an
`[[hybrid:confidence=0.7812]]` trailer on the answer — the client parses both.
Hand off when `confidence < threshold` (default `0.85`).

Per-engine notes:

- **Cactus** runs from the `Cactus-Compute/gemma-4-E2B-it` bundle (probe baked
  in) and applies the handoff itself; the numeric score comes from the SDK.
- **Transformers** Python API works today; `transformers serve` needs a small
  upstream fix to load the model.
- **MLX** — `cactus-mlx-server` wraps stock `mlx_lm.server` (same flags and
  endpoints) and adds the top-level `confidence` field, on the final SSE chunk
  when streaming. The wrapper is one dependency-free file,
  [`cactus_hybrid/mlx_server.py`](cactus_hybrid/mlx_server.py) — copy it into
  any project and run `python mlx_server.py --model …` with only mlx-lm
  installed. The Python API needs nothing at all: `model.last_confidence`
  after `generate()`.
- **llama.cpp** returns the `confidence` field — verified end to end.

## Development

```bash
pip install -e '.[dev]'
ruff check .
```

The code is MIT-licensed. Gemma model use remains subject to the Gemma terms.
