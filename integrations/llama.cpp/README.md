# gemma-4-e2b-it-hybrid llama.cpp fork

Patch series adding the Cactus-Compute **gemma-hybrid** model
(google/gemma-4-E2B-it + "handoff probe" head) to llama.cpp, so that
`llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF` generates text *and*
returns a top-level `"confidence": <float>` field in completion responses.

## Layout

```
PIN                      pinned upstream release tag (b10076)
patches/                 git format-patch series (apply on top of the pin)
apply.sh                 clone pin + git am patches + cmake build + probe test
make_test_gguf.py        fabricate a tiny random-weight gemma-4-e2b-it-hybrid GGUF
upstream/                working clone (branch gemma-hybrid, commits = patches)
```

## Design

### What the probe is

A tiny float32 head that consumes the residual-stream **output of decoder
layer 28** (0-based) at the positions that predict each generated token
(row 0 = last prompt position from prefill, row t = generated token t;
first 1024 rows only) and produces `p_wrong` = P(answer is wrong).
`confidence = 1 - p_wrong`.

Per row: `x = LayerNorm(x, eps=1e-5) * norm.w + norm.b;
p = relu(proj @ x + proj.b)` (32 dims); raw score
`s = dot(p, attn_query)/sqrt(32)`. At the end of generation: softmax over
all scores, weighted-pool the `p` rows, then a 32->128->64->1 relu MLP and
a sigmoid. The decomposition is incremental-friendly: per token only the
projected 32-dim row and its raw score are stored (softmax needs all
scores, so finalization happens at read time).

### How it maps onto llama.cpp (b10076)

- **Arch**: new `gemma-4-e2b-it-hybrid` (`LLM_ARCH_GEMMA_4_E2B_IT_HYBRID`);
  all identifiers follow the model name gemma-4-e2b-it-hybrid (HF class
  `Gemma4E2BItHybridForCausalLM`). The model class
  `llama_model_gemma_4_e2b_it_hybrid` derives from `llama_model_gemma4` and only
  adds hparams (`probe_layer`, default 28; `probe_tokens_max`, default
  1024, both stored as GGUF KVs `gemma-4-e2b-it-hybrid.probe_layer` /
  `.probe_tokens_max`) and the probe tensor loading. **The gemma4 graph is
  reused unchanged**: at b10076 every per-arch graph already records the
  per-layer residual stream in `llm_graph_result::t_layer_inp[il]`
  (PR #18039 machinery used by EAGLE3/MTP), and the residual *output* of
  layer 28 is exactly the *input* of layer 29, i.e. `t_layer_inp[29]`.
- **Probe tensors** (GGUF names, all F32, on the CPU buffer via
  `LLM_TENSOR_LAYER_INPUT` classification; `llama-quantize` never touches
  them):

  | GGUF | shape (ggml ne) | HF source (`handoff_probe.*`) |
  |---|---|---|
  | `probe.norm.weight/.bias` | [1536] | `norm.weight/.bias` |
  | `probe.proj.weight/.bias` | [1536,32] / [32] | `proj.weight/.bias` |
  | `probe.attn_q.weight` | [32] | `attn_query` |
  | `probe.head0.weight/.bias` | [32,128] / [128] | `head.0.*` |
  | `probe.head1.weight/.bias` | [128,64] / [64] | `head.2.*` |
  | `probe.head2.weight/.bias` | [64,1] / [1] | `head.4.*` |

  (`head.0/2/4` are the Linear indices of the HF `nn.Sequential`.)
- **Runtime**: `llama_probe` (`src/llama-probe.{h,cpp}`) is a plain-C++
  float32 implementation owned by `llama_context` (no ggml graph - the head
  is ~55K flops/token). At context creation the probe weights are copied
  out of the model tensors into host vectors. A new
  `cparams.probe_layer_inp` makes `llm_graph_result::set_outputs()` call
  `ggml_set_output` on `t_layer_inp[probe_layer+1]` so the scheduler keeps
  it readable. After each ubatch, `llama_context::probe_accept()`
  synchronizes the scheduler and feeds each **output-flagged** row
  (`ubatch.output[i]`, i.e. the positions that predict a token - the same
  rows that get logits) to the per-`seq_id` accumulator. Decoding a token
  at pos 0 auto-resets that sequence.
  Reductions use double accumulators with float32 rounding per step; the
  golden test shows exact agreement with the numpy reference.
- **Public API** (in `src/llama-ext.h`, the fork's staging header for new
  API - `llama.h` proper was avoided because upstream stages new calls
  there, and `llama_model_is_hybrid()` already exists with a different
  meaning, hybrid *memory*, hence the `llama_probe_*` naming):
  - `bool  llama_model_has_probe(const llama_model *)`
  - `float llama_probe_confidence(llama_context *, llama_seq_id)` -> `1 - p_wrong`, `-1` when unavailable
  - `void  llama_probe_reset(llama_context *, llama_seq_id)`
- **Server**: `server_task_result_cmpl_final.confidence` (default `-1`) is
  populated in `send_final_response()` via
  `llama_probe_confidence(slot.ctx_tgt, slot.id)` (slot id == seq id) and
  emitted - only when `>= 0`, i.e. only for hybrid models - in:
  - `/completion` (non-OAI) response,
  - OAI text (`/v1/completions`) and chat (`/v1/chat/completions`) final JSON,
  - the final SSE chunk when streaming (same placement as `timings`).
  `launch_slot_with_task()` resets the slot's probe state so a new request
  reusing a cached prompt does not inherit rows from the previous one.

## Patch series (PIN = b10076)

| # | commit | summary |
|---|---|---|
| 1 | `gguf-py : add gemma-4-e2b-it-hybrid arch with handoff probe tensors` | MODEL_ARCH/MODEL_TENSORS/TENSOR_NAMES/tensor_mapping + probe KV keys + writer helpers |
| 2 | `conversion : support Gemma4E2BItHybridForCausalLM (gemma-4-e2b-it-hybrid)` | converter class (Gemma4Model subclass): renames `handoff_probe.*`, forces F32, writes probe KVs |
| 3 | `llama : add gemma-4-e2b-it-hybrid arch (gemma4 + handoff probe tensors)` | C++ arch enums/names/tensor infos, hparams, model class + tensor loading, quantize exclusion |
| 4 | `llama : add handoff probe runtime and staging API` | `llama_probe`, context integration, `llama_probe_*` API |
| 5 | `server : report handoff probe confidence for gemma-4-e2b-it-hybrid models` | `confidence` field in all completion responses + slot lifecycle reset |
| 6 | `tests : add gemma-4-e2b-it-hybrid handoff probe golden test` | ctest `test-gemma-4-e2b-it-hybrid-probe` with real npz weights + numpy goldens |

### Upstreaming split plan

The series is ordered so it can be split into independent PRs:

1. **arch PR** = patches 1 + 2 + 3 (model can be converted, loaded and run;
   probe tensors load but are inert).
2. **probe runtime PR** = patch 4 (depends on 1-3), plus patch 6 as its test.
3. **server field PR** = patch 5 (depends on 4).

Upstream caveats: the test embeds the real probe weights (~1.5 MB header);
for an upstream PR regenerate it with synthetic weights and goldens. The
API additions live in `llama-ext.h` per this tree's convention and would
move to `llama.h` once stabilized.

## Build / test status

| check | status |
|---|---|
| `cmake -B build -DGGML_METAL=ON && cmake --build build -j` (macOS arm64, Apple clang 17) | PASS (clean) |
| `ctest -R gemma-hybrid` (golden probe test, tol 1e-4) | PASS (observed err 0.0 on all 5 cases) |
| `llama-server --help` smoke | PASS |
| patch series `git am` on a fresh `b10076` clone | PASS (all 6 apply cleanly) |
| tiny-model `llama-cli -m tiny-gemma-4-e2b-it-hybrid.gguf -p "hi" -n 8 -st` | PASS (generates, no crash; note: this tree's CLI needs `-st`, not `-no-cnv`, for one-shot runs) |
| tiny-model `llama-server` `/completion` | PASS (`"confidence": 0.449...` in response) |
| tiny-model `/v1/chat/completions` | PASS (`"confidence": 0.2938...` top-level) |
| tiny-model chat, second request (slot reset + prompt cache) | PASS (0.29379 vs 0.29380 - not accumulating; ~1e-5 delta comes from the cached-prefill decode path on Metal) |
| tiny-model chat with `"stream": true` | PASS (final SSE chunk carries `"confidence"` next to `timings`) |
| real gemma-hybrid weights end-to-end (convert + generate) | NOT RUN (no weights available) |

### Tiny-model smoke

`make_test_gguf.py` fabricates a ~69 MB random-weight gemma-4-e2b-it-hybrid GGUF
(4 layers, hidden 1536, `probe_layer=2` via KV so the probe path still
exercises; tokenizer = truncated copy of the in-tree
`models/ggml-vocab-gemma-4.gguf` vocab with consistently filtered BPE
merges; probe tensors = the real `gemma_e2b_probe.npz`).

## Known gaps / risks

- **Speculative decoding**: with a draft model, target-context decodes
  carry output flags for draft positions that may be rejected; those rows
  would enter the probe accumulator. Out of scope for v1 (probe models
  are not expected to run with a draft model).
- **Per-ubatch scheduler sync**: `probe_accept()` calls
  `ggml_backend_sched_synchronize` once per ubatch for hybrid models
  (correctness over pipelining). Non-hybrid models are unaffected.
- **`response_fields`**: on `/completion`, a user-supplied
  `response_fields` filter that does not list `confidence` will drop the
  field (matches existing behavior for all non-listed fields).
- **Anthropic / OpenAI-Responses server endpoints** do not carry the
  field yet (only /completion, OAI text + chat, and their SSE finals).
- **probe_layer bounds**: load fails unless `probe_layer + 1 < n_layer`
  (t_layer_inp captures layer *inputs*; the last layer's output is not
  recorded). Fine for E2B (35 layers, probe_layer 28).
- The b10076 `conversion/` package emits the vocab via `LlamaHfVocab`;
  converting a real HF checkpoint needs `tokenizer.json` etc. present -
  untested here (no weights).
