# vLLM (CUDA)

vLLM loads out-of-tree architectures through its plugin system — one pip
install, then the stock serve command:

```bash
pip install vllm gemma-4-e2b-it-hybrid-vllm
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid
```

To get the confidence returned in responses, enable the bundled connector
(exact JSON documented in `integrations/vllm/gemma-4-e2b-it-hybrid-vllm/README.md`):

```bash
vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid \
  --kv-transfer-config '{"kv_connector": "Gemma4E2BItHybridConnector", "kv_role": "kv_producer"}'
```

The score arrives in the standard chat-completions JSON under
`kv_transfer_params.confidence`; the demo client reads it automatically:

```bash
cactus-hybrid --endpoint http://localhost:8000/v1
```

Without the connector flag the model still serves normally (text only, no
confidence).

Status: **plugin source in `integrations/vllm/`** — probe math is CPU-tested;
the serving path needs validation on a CUDA host before PyPI release.
