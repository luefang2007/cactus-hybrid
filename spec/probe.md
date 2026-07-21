# Handoff probe contract

This is the normative contract for running the released gemma-4-e2b-it-hybrid handoff
probe in any inference engine. The reference implementation is
[`src/cactus_hybrid/probe.py`](../src/cactus_hybrid/probe.py); the released
checkpoint is [`src/cactus_hybrid/assets/gemma_e2b_probe.npz`](../src/cactus_hybrid/assets/)
(Gemma 4 E2B v10.1 single-query probe). An engine implementation conforms when
it reproduces the reference `p_wrong` within `1e-4` on the vectors in
[`conformance/`](../conformance/).

## Input

A float32 matrix `X` of shape `[T, 1536]`:

- Row `t` is the **residual-stream output of decoder layer index 28**
  (0-based; in Hugging Face `generate` terms `hidden_states[step][29]`, since
  index 0 is the embedding output) at the position that **predicts** generated
  token `t`. Row 0 is therefore the last prompt position from prefill; row `t`
  is the position where generated token `t` was fed.
- Only the first **1024** rows are scored; drop the rest.
- Compute in float32. Quantized engines use their dequantized activations;
  conformance tolerance for end-to-end engine runs is looser (see
  `conformance/README.md`) but the probe head itself must be float32.

## Weights (checkpoint keys and shapes)

| key | shape |
|---|---|
| `norm.weight`, `norm.bias` | `[1536]` |
| `proj.weight`, `proj.bias` | `[32, 1536]`, `[32]` |
| `attn_query` | `[32]` |
| `head.0.weight`, `head.0.bias` | `[128, 32]`, `[128]` |
| `head.2.weight`, `head.2.bias` | `[64, 128]`, `[64]` |
| `head.4.weight`, `head.4.bias` | `[1, 64]`, `[1]` |

In the Hugging Face checkpoint the same tensors live in `model.safetensors`
under the prefix `handoff_probe.` (e.g. `handoff_probe.proj.weight`).

## Math

```
x = LayerNorm(X, eps=1e-5) * norm.weight + norm.bias      # [T, 1536]
p = relu(x @ proj.weight.T + proj.bias)                   # [T, 32]
s = p @ attn_query / sqrt(32)                             # [T]
w = softmax(s)          # subtract max before exp
pooled = w @ p                                            # [32]
h = relu(head.0.weight @ pooled + head.0.bias)            # [128]
h = relu(head.2.weight @ h + head.2.bias)                 # [64]
logit = head.4.weight @ h + head.4.bias                   # [1]
p_wrong = sigmoid(logit)
confidence = 1 - p_wrong
```

An incremental implementation only needs to keep, per sequence, the projected
rows `p_t` (32 floats) and raw scores `s_t` (one float) for up to 1024 tokens;
the softmax, pooling, and MLP head run once at end of generation.

## Decision rule

`confidence < threshold` → hand off. The released default threshold is
**0.85**.
