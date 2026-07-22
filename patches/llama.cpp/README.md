# gemma-4-e2b-it-hybrid for llama.cpp

Patch series adding the `gemma-4-e2b-it-hybrid` architecture (Gemma 4 E2B + the
handoff probe head) to llama.cpp at tag `b10076`, so `llama-server -hf
Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF` returns text plus a top-level
`"confidence"` field.

```
PIN         pinned upstream tag (b10076)
patches/    git format-patch series applied on top of the pin
apply.sh    clone the pin, apply the patches, build, run the golden test
install.sh  build (via apply.sh) and put the patched llama-server on PATH
```

## Build

`./apply.sh` clones the pinned tag, applies the patch series, builds, and runs
the golden probe test; the server binary lands at
`upstream-from-patches/build/bin/llama-server`. When rebasing onto a newer
upstream tag, bump `PIN` and re-run `apply.sh` to confirm `git am` + build +
golden test still pass.

## Integration

The arch `gemma_4_e2b_it_hybrid` derives from `gemma4` and reuses its graph
unchanged; the probe tensors ride in the GGUF as F32 `probe.*` (`llama-quantize`
skips them) and the scoring head runs as plain C++ (`src/llama-probe.*`, owned by
`llama_context`). The server populates `confidence` in `send_final_response()`
for hybrid models only. See the patch diffs for details.

## Patch series

| # | summary |
|---|---|
| 1 | gguf-py: arch + probe tensors + KV keys |
| 2 | conversion: `Gemma4E2BItHybridForCausalLM` → GGUF (probe F32, reads `probe_layer`/`probe_max_tokens`) |
| 3 | llama: C++ arch (gemma4 + probe tensor loading, quantize exclusion) |
| 4 | llama: probe runtime + `llama_probe_*` API |
| 5 | server: `confidence` field in completion responses |
| 6 | tests: golden probe ctest vs the numpy reference |

Splits into three upstream PRs: arch (1–3), probe runtime (4, +6 as its test),
server field (5). For upstream, regenerate the test with synthetic weights (it
currently embeds the real ~1.5 MB probe), and move the API from `llama-ext.h` to
`llama.h`.

## Known gaps

- Speculative decoding would feed rejected draft rows into the probe (out of scope).
- `probe_accept()` syncs the scheduler once per ubatch for hybrid models only.
- A `/completion` `response_fields` filter omitting `confidence` drops it.
- Anthropic / OpenAI-Responses endpoints don't carry the field yet.
- Requires `probe_layer + 1 < n_layer` (fine for E2B: 35 layers, probe 28).
