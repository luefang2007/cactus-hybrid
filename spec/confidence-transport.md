# Confidence transport

How the per-generation confidence reaches API clients, per engine class.
Client-side extraction is implemented once in
[`src/cactus_hybrid/confidence.py`](../src/cactus_hybrid/confidence.py) and
works against every transport below.

## 1. Structured field (preferred)

Engines whose servers can extend the chat-completions schema return a
**top-level `"confidence"` float** on the response object — and, when
streaming, on the **final SSE chunk**:

```jsonc
{
  "id": "...", "object": "chat.completion",
  "choices": [{ "message": { "content": "..." }, "finish_reason": "stop" }],
  "confidence": 0.7812
}
```

Used by: **Cactus** (native), **MLX** (`cactus-mlx-server`), and **llama.cpp**
(our patch series in `integrations/llama.cpp/`). Ollama needs explicit fields
at its runner, internal response, and public API layers; a llama.cpp field is
not automatically preserved by its typed response pipeline.

vLLM variant: the score arrives inside the response's existing
`kv_transfer_params` extension dict as `{"confidence": 0.7812}` (delivered by
the `gemma-4-e2b-it-hybrid-vllm` KV connector). Clients must accept both spellings.

## 2. In-band trailer

Engines whose servers cannot carry extra response fields append the score to
the assistant content as the final line:

```
The clause creates unlimited liability...
[[hybrid:confidence=0.7812]]
```

Format, exactly: `\n[[hybrid:confidence=D.DDDD]]` — ASCII, one leading
newline, the value printed with four decimal places, nothing after it.
Clients strip the trailer before display; `TrailerStripper` does this
incrementally so a streamed UI never shows a partial trailer.

## 3. Absent

A plain model on an unpatched engine produces neither transport. Clients must
treat missing confidence as "no signal" (display it, never hand off on it).

## Precedence

When multiple transports appear, structured beats in-band; the last structured
value seen wins (streaming engines send it on the final chunk).
