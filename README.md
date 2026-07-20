# Cactus Hybrid Demo

Cactus Hybrid combines on-device and cloud inference by training on-device models to know when to hand off to cloud.

Our first release is a hybrid-native **Gemma 4 E2B** variant:

```text
You: Explain why this contract clause is risky.
[local · 78.0%]: The clause…
[cloud]: The clause…
```

The local answer streams when the runtime exposes generated-token activations during
streaming. On handoff it is struck through and replaced by the streamed cloud answer.
Cactus 2.0.1 scores the native probe before displaying its local answer, while the cloud
replacement still streams.

## Runtimes

| Runtime | Best for |
|---|---|
| **Cactus** | **ARM-based consumer devices, including Macs, iOS, Android, Raspberry Pi, and similar edge hardware.** |
| MLX | Apple Silicon development and experiments with converted MLX weights. |
| llama.cpp | Not supported yet; it needs a layer-28 activation-capture adapter before it can run this probe correctly. |
| Transformers | CUDA systems, x86 machines, and a broadly compatible reference implementation. |

## Quickstart

### Automatic (recommended)

With [uv](https://docs.astral.sh/uv/), setup and runtime selection are one command:

```bash
git clone https://github.com/cactus-compute/cactus-hybrid-demo
cd cactus-hybrid-demo
uv run cactus-hybrid
```

`cactus-hybrid` defaults to `--runtime auto`. Installation and runtime selection follow
the current platform: Cactus on ARM devices, including Cactus/Metal on Apple Silicon;
Transformers on x86 and other platforms.

The portable Python/pip equivalent is:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
cactus-hybrid
```

Editable installation (`pip install -e .`) is reserved for contributors.

### Cactus

```bash
uv run --extra cactus cactus-hybrid --runtime cactus
```

Cactus downloads the CQ4 Gemma bundle on first use. The demo ships the native probe and
automatically adds it to older cached bundles. Apple Silicon uses `backend=metal`.

### MLX

```bash
uv run --extra mlx cactus-hybrid \
  --runtime mlx \
  --mlx-model ./weights/gemma-4-e2b-it-mlx-4bit
```

MLX requires Gemma weights converted for MLX.

### llama.cpp

llama.cpp is not wired up yet. Supporting it requires exposing the exact generated-token
residual state at layer 28; logits alone are insufficient for this probe.

### Transformers

```bash
uv run --extra transformers cactus-hybrid --runtime transformers
```

For CUDA INT4:

```bash
uv run --extra transformers-int4 cactus-hybrid \
  --runtime transformers \
  --quantization int4
```

`python -m cactus_hybrid_demo` is equivalent to `cactus-hybrid`.

## Runtime selection

Plain `cactus-hybrid` is equivalent to `cactus-hybrid --runtime auto` and uses this
waterfall:

| Platform | Primary | Fallback |
|---|---|---|
| Apple Silicon | Cactus/Metal | MLX, then Transformers |
| Other ARM | Cactus | Transformers |
| x86/other | Transformers | — |

MLX remains an explicit fallback unless `--mlx-model` is supplied.

## Cloud providers

OpenRouter is the default:

```bash
export OPENROUTER_API_KEY=...
cactus-hybrid --cloud-model moonshotai/kimi-k2.5
```

Any OpenAI-compatible endpoint uses the same adapter:

```bash
export MY_PROVIDER_KEY=...
cactus-hybrid \
  --provider openai-compatible \
  --cloud-base-url https://provider.example/v1 \
  --cloud-key-env MY_PROVIDER_KEY \
  --cloud-model provider/model
```

If no key is set, the demo asks once on the first handoff. An empty key keeps the local
answer. Use `--provider none` or `--no-key-prompt` for fully local/unattended runs.

## Controls

```text
/thinking          show the previous turn's full reasoning
/history [on|off]  toggle conversation history
/clear             clear conversation history
/quit              exit
```

Useful flags:

```text
--threshold 0.85   hand off below 85% local correctness confidence
--max-tokens 4096
--single-turn
--no-reasoning
```

Reasoning and history are on by default. Cloud handoff receives the original prompt and
resolved conversation history—not the discarded local draft or private reasoning.

## What is shared—and what is not

Shared code owns messages, reasoning display, probe math, confidence routing, providers,
and the terminal UX. Runtime adapters own tokenization, quantization, activation capture,
KV caches, device selection, sampling, and cancellation.

| Runtime | Probe path | Local stream before score | Quantization |
|---|---|---:|---|
| Cactus | native `handoff_probe.bin` | No; buffered until the probe is scored | CQ1–CQ4 |
| Transformers | layer-28 hidden states + NumPy probe | Yes | native dtype; INT4 on CUDA |
| MLX | layer-28 wrapper + NumPy probe | Yes | determined by converted MLX weights |

Cactus 2.0.1 returns the local draft and native probe score together. The demo then owns
the user-facing threshold, provider routing, and strikethrough/cloud transition.

## Probe contract

- Model: `google/gemma-4-E2B-it`
- Layer: 28, zero-indexed
- Input: generated-token residual states shaped `[tokens, 1536]`
- Window: first 1,024 generated tokens
- Output: `p_wrong`; displayed confidence is `1 - p_wrong`
- Decision: hand off when `confidence < threshold`

The included `.npz` is a runtime-neutral export of the released probe. Cactus uses the
equivalent probe packaged in its converted bundle. Do not assume that the same layer number
in another engine is the same tensor: parity must cover tokenization, activation location,
layout, and score.

## Development

```bash
pip install -e '.[dev]'
pytest
ruff check .
```

The code is MIT-licensed. Gemma model use remains subject to the Gemma terms.
