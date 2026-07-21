# Ollama

```bash
ollama run cactus-compute/gemma-4-e2b-it-hybrid
```

Status: **not yet available — honestly gated.** Ollama runs stock upstream
`llama-server` internally (since v0.30.0) and pins a llama.cpp version, so
support arrives by:

1. the `gemma-4-e2b-it-hybrid` architecture merging into llama.cpp
   (our patch series in `integrations/llama.cpp/` is the submission),
2. Ollama bumping its pinned `LLAMA_CPP_VERSION`,
3. a small Ollama-side PR plumbing the `confidence` field through
   `/api/chat` and the OpenAI-compatible endpoint,
4. publishing the model to the ollama.com registry under the
   `cactus-compute` namespace.

There is no plugin mechanism or registry workaround on stock Ollama — a GGUF
with an architecture the pinned llama.cpp doesn't know fails to load. Until
the chain above completes, Ollama users can run the same GGUF with the
patched `llama-server` from `quickstarts/llamacpp.md`.
