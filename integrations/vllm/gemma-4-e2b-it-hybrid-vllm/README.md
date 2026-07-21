# gemma-4-e2b-it-hybrid-vllm

vLLM plugin that serves **Cactus-Compute/gemma-4-e2b-it-hybrid** (google/gemma-4-E2B-it
plus the Cactus *handoff probe* head) with a per-response **confidence**
(`1 - p_wrong`) in the standard chat-completions JSON.

```bash
pip install gemma-4-e2b-it-hybrid-vllm

# Text only (no confidence, zero overhead):
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid

# With confidence in every response:
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid \
  --kv-transfer-config '{"kv_connector": "Gemma4E2BItHybridConnector", "kv_role": "kv_both", "kv_connector_module_path": "gemma_4_e2b_it_hybrid_vllm.connector"}'
```

The package registers `Gemma4E2BItHybridForCausalLM` through the
`vllm.general_plugins` entry point, so stock `vllm serve` resolves the
checkpoint's architecture with no extra flags. The `--kv-transfer-config`
flag is **optional**: without it the model behaves exactly like vLLM's
in-tree `Gemma4ForCausalLM` (probe weights are loaded but never run).

With the connector, the confidence arrives in `kv_transfer_params`:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Cactus-Compute/gemma-4-e2b-it-hybrid",
       "messages": [{"role": "user", "content": "What is the capital of France?"}]}' \
  | jq '{text: .choices[0].message.content, confidence: .kv_transfer_params.confidence}'
```

```json
{"text": "The capital of France is Paris.", "confidence": 0.93}
```

`confidence` is `null` when it cannot be computed (see *Constraints*).

## How it works

The probe contract: score float32 hidden states `[T, 1536]` taken from the
**output of decoder layer 28** at the position that predicted each generated
token (row 0 = last prompt position), first 1024 rows;
`p_wrong = sigmoid(MLP(attention_pool(relu(proj(LayerNorm(x))))))`.

The math splits cleanly into a **per-token frontend** (LayerNorm + proj +
relu, `[T,1536] -> [T,32]`, request-independent) and a **per-request
finalization** (attention pool + MLP head), which maps onto vLLM V1's
architecture as follows:

* **`model.py` — `Gemma4E2BItHybridForCausalLM(Gemma4ForCausalLM)`** (worker side)
  * Loads `handoff_probe.*` checkpoint weights automatically: the probe
    module attribute is named `handoff_probe` and its parameter names mirror
    the checkpoint keys, so Gemma4's `AutoWeightsLoader` picks them up.
  * Captures layer-28 output for every token of every step via the Eagle3
    aux-hidden-state mechanism (`set_aux_hidden_state_layers((29,))`; aux
    index 0 is the embedding output, so layer L's output is index L+1). The
    capture is traced into the compiled `Gemma4Model` graph, making it
    torch.compile- and piecewise-cudagraph-safe.
  * Runs the frontend on the captured rows and scatters the `[T,32]`
    features into a paged, float32 **probe-feature cache indexed by the
    KV-cache `slot_mapping`** of the first non-KV-shared full-attention
    layer (read from the forward context's per-layer attention metadata).
* **`connector.py` — `Gemma4E2BItHybridConnector`** (scheduler side)
  * In `request_finished` / `request_finished_all_groups` (invoked once per
    finished request, *before* its KV blocks are freed), it converts the
    request's block ids for that same KV-cache group into slots for
    positions `num_prompt-1 .. num_tokens-2` (capped at 1024 rows), gathers
    the cached features, runs the pooling head, and returns
    `{"confidence": 1 - p_wrong}` — vLLM places that dict verbatim into the
    response's `kv_transfer_params`.

### Why slot-keyed accumulation?

Model `forward()` sees a **flattened token batch** (prefill and decode of
many requests interleaved, order chosen by the runner's persistent batch)
and has no request identities or lifecycle. Mirroring vLLM's
extract_hidden_states feature (`ExampleHiddenStatesConnector` +
`CacheOnlyAttentionLayer`), we key per-token data by KV **slot** instead of
by row order. This is order-independent and largely self-healing:

* **Chunked prefill / mixed batches**: every row carries its own slot.
* **Preemption + recompute**: recomputed tokens overwrite their (possibly
  new) slots; the block ids read at finish always reflect the live mapping.
* **Prefix caching**: a request reusing cached blocks reuses probe features
  computed by the original request over the *same* token prefix at the same
  positions — exactly the values the probe needs.

### The in-process handoff (`_state.py`)

The feature cache lives on the GPU in the worker; `request_finished` runs in
the scheduler. There is **no** worker-to-scheduler channel in vLLM that
arrives before `request_finished` for a request finishing in the same step,
so the connector reads the cache through a module-level registry — valid
because with the default single-GPU `UniProcExecutor` the V1 scheduler and
the worker share the EngineCore process. On multi-process executors the
registry is empty and the connector logs one warning and returns
`confidence: null` instead of failing.

## Constraints

Fail fast with a clear error when the connector is configured:

* `--speculative-config` (Eagle3 and the probe both consume the
  aux-hidden-state channel),
* `--kv-sharing-fast-prefill` (bypasses aux capture in `Gemma4Model`),
* pipeline parallelism (aux indices are PP-rank-relative).

Degrade to `confidence: null`:

* tensor parallelism / any multi-process executor (see above),
* dual-batch overlap (per-layer metadata becomes per-microbatch lists;
  capture skips those steps),
* requests that finish with zero generated rows (e.g. aborted mid-prefill).

Known risks (untested, documented rather than handled):

* **FULL cudagraph mode**: the per-step eager capture in the subclass
  forward assumes the default piecewise mode; with full-graph capture the
  Python side of the capture would not re-run per step. Use the default
  `cudagraph_mode` (piecewise).
* **Speculative-decoding rejects** would leave transiently stale rows
  (overwritten on the next accepted step); currently rejected at startup
  anyway (see above).
* **MultiConnector nesting** is detected (the probe activates) but the
  confidence path is only exercised with `Gemma4E2BItHybridConnector` as the
  top-level connector.
* Cache memory: `num_kv_slots * 32 * 4` bytes (128 B/slot), grown on
  demand starting at 32 MiB. Roughly 1–2 % of the KV cache itself.
* A per-step `slots.max()` device sync (small; the sampler syncs every step
  anyway).

## Test status

* **Probe math: TESTED** on CPU. `tests/test_probe.py` (26 tests) validates
  the torch module against a NumPy reference implementation of the probe
  contract, using the released checkpoint
  (`src/cactus_hybrid/assets/gemma_e2b_probe.npz`) and random inputs:
  reference equivalence over many shapes/seeds, the 1024-row cap, exactness
  of the incremental split (`features` + `p_wrong_from_features` ==
  monolithic `p_wrong`), bf16 upcasting, and state-dict/npz key parity.

  ```bash
  pip install pytest numpy torch
  PYTHONPATH=. pytest tests/test_probe.py
  ```

* **vLLM integration: UNTESTED** — this was authored on a macOS arm64
  machine that cannot run vLLM. All imports, class names, and hook
  signatures were verified against vLLM source at commit
  `de6ec294ef0772673ade8fa3abf3f61f501880ae` (main, 2026-07-21,
  post-v0.25.1; the touched APIs are identical in v0.25.1).

### CUDA smoke-test recipe

On a CUDA host (1 GPU, TP=1):

```bash
python -m venv .venv && . .venv/bin/activate
pip install "vllm>=0.25.1,<0.26"
pip install -e .

# 1. Plugin + model resolution, no connector:
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid --port 8000 &
#    expect log: "gemma-4-e2b-it-hybrid: Gemma4E2BItHybridConnector not configured; serving text-only"
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Cactus-Compute/gemma-4-e2b-it-hybrid","messages":[{"role":"user","content":"hi"}]}' \
  | jq '.choices[0].message.content, .kv_transfer_params'   # text + null
kill %1

# 2. With the connector:
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid --port 8000 \
  --kv-transfer-config '{"kv_connector": "Gemma4E2BItHybridConnector", "kv_role": "kv_both", "kv_connector_module_path": "gemma_4_e2b_it_hybrid_vllm.connector"}' &
#    expect log: "gemma-4-e2b-it-hybrid: handoff probe enabled (layer 28 output, slot layer model.layers.N.self_attn.attn)"
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Cactus-Compute/gemma-4-e2b-it-hybrid","messages":[{"role":"user","content":"What is 2+2?"}]}' \
  | jq '.kv_transfer_params.confidence'                     # float in (0, 1)

# 3. Exercise the row cap and batching:
#    - one request with "max_tokens": 1500 (confidence must still be finite),
#    - 32 concurrent requests (confidences must be stable / per-request),
#    - a request sharing a long prompt prefix with a previous one
#      (prefix-cache path).
# 4. Numerical spot-check: run the same prompt through the HF reference
#    pipeline (src/cactus_hybrid) and compare confidence to ~2 decimals
#    (bf16 model numerics differ slightly between engines).
```

## Package layout

```
gemma_4_e2b_it_hybrid_vllm/
  __init__.py    # vllm.general_plugins entry point: register()
  probe.py       # pure-torch probe (no vllm dependency, unit-tested)
  model.py       # Gemma4E2BItHybridForCausalLM (Gemma4ForCausalLM subclass)
  connector.py   # Gemma4E2BItHybridConnector (KV connector, optional)
  _state.py      # in-process model <-> connector registry
tests/
  test_probe.py  # CPU-only conformance tests vs NumPy reference
```
