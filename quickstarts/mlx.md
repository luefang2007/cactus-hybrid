# MLX (Apple Silicon)

mlx-lm (≥ 0.30.1) loads custom architectures from the model repo via its
`model_file` remote-code mechanism, so stock commands run the probe in-engine:

```bash
pip install mlx-lm
mlx_lm.server --model Cactus-Compute/gemma-hybrid-mlx --trust-remote-code
```

`mlx_lm.chat` and `mlx_lm.generate` work the same way, and all commands also
accept the base repo directly (`--model Cactus-Compute/gemma-hybrid`) — the
architecture file ships in both; `-mlx` is the quantized conversion.

Then:

```bash
cactus-hybrid --endpoint http://localhost:8080/v1
```

Python API:

```python
from mlx_lm import load, generate

model, tokenizer = load("Cactus-Compute/gemma-hybrid-mlx", trust_remote_code=True)
text = generate(model, tokenizer, prompt=prompt)
print(model.last_confidence)
```

Caveats:
- On mlx-lm ≤ 0.31.3 the `--trust-remote-code` gate for `model_file` is not
  yet enforced; pass it anyway — newer releases require it.
- MLX today surfaces confidence to Python callers only; `mlx_lm.server`
  responses have no field for it and the model cannot inject trailer tokens.
  Server-side surfacing is tracked as an mlx-lm contribution.

Status: **works once the `-mlx` repo ships** (source: `integrations/huggingface/mlx/`).
