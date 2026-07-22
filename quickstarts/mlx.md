# MLX (Apple Silicon)

The `-mlx` model repo carries the probe **inside the model** via mlx-lm's
`model_file` remote-code mechanism, so stock mlx-lm loads and runs it with no
code from this repository.

## Python API — stock mlx-lm, nothing else

```bash
pip install 'mlx-lm>=0.31.3,<0.32'
```

```python
from mlx_lm import load, generate

model, tokenizer = load("Cactus-Compute/gemma-4-e2b-it-hybrid-mlx")
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is 2+2?"}], add_generation_prompt=True
)
text = generate(model, tokenizer, prompt=prompt)
print(model.last_confidence)  # float in [0, 1] (1 - p_wrong), or None
```

(`mlx_lm.load()` grows a `trust_remote_code` gate for `model_file` in releases
after 0.31.x; on the pinned versions it takes no such argument.)

## HTTP server

Stock `mlx_lm.server` runs the model but never serializes model metadata, so
the confidence stays inside the process. `cactus-mlx-server` wraps it and adds
exactly one thing to the wire format: a top-level `confidence` float on the
completion response — on the **final SSE chunk** when streaming. Everything
else (flags, endpoints, streaming, sampling, model downloads) is
`mlx_lm.server`'s own.

From a clone:

```bash
pip install -e '.[mlx]'
cactus-mlx-server --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx --trust-remote-code
```

Or drop it into your own project — the server is one dependency-free file,
[`src/cactus_hybrid/mlx_server.py`](../src/cactus_hybrid/mlx_server.py)
(stdlib + mlx-lm only):

```bash
pip install 'mlx-lm>=0.31.3,<0.32'
python mlx_server.py --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx --trust-remote-code
```

Pass `--model` explicitly: `mlx_lm.server`'s `/v1/models` lists every model in
your HF cache, and it loads whichever one a request names.

## Reading the score from your app

Any OpenAI-compatible client works unchanged; the score is one extra field.

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Cactus-Compute/gemma-4-e2b-it-hybrid-mlx",
  "messages": [{"role": "user", "content": "What is 2+2?"}]
}' | jq '{answer: .choices[0].message.content, confidence}'
```

With the OpenAI Python SDK the field survives as a pydantic extra:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
resp = client.chat.completions.create(
    model="Cactus-Compute/gemma-4-e2b-it-hybrid-mlx",
    messages=[{"role": "user", "content": "What is 2+2?"}],
)
print(resp.choices[0].message.content, resp.confidence)

# Streaming: the score rides the final chunk.
confidence = None
for chunk in client.chat.completions.create(model=..., messages=..., stream=True):
    confidence = (chunk.model_extra or {}).get("confidence", confidence)
```

Treat a missing field as "no signal" — never as high confidence
([`spec/confidence-transport.md`](../spec/confidence-transport.md)). Or run
the demo client for the full local-answer/cloud-handoff loop:

```bash
cactus-hybrid --endpoint http://localhost:8080/v1 --model Cactus-Compute/gemma-4-e2b-it-hybrid-mlx
```

## Caveats

- mlx-lm is pinned to `>=0.31.3,<0.32`: the server wrapper hooks
  `mlx_lm.server` internals and is validated against that range. An
  incompatible release fails at startup with a version message.
- For probe models the server disables request batching and serializes
  completions — the released model has one generation-global capture buffer,
  so this trades throughput for a score that always belongs to its own
  request. Lifts once mlx-lm gains per-request generation hooks.
- Speculative decoding (`--draft-model`) is rejected for probe models.
- Plain (non-probe) models serve normally through `cactus-mlx-server` with no
  `confidence` field and no batching restriction.

Status: **working end to end** — HF repo (`model_file`) + single-file server
wrapper (model source: `integrations/huggingface/mlx/`).
