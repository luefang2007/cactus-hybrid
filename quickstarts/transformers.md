# Transformers

The model repo ships its own architecture code (Hub remote code), so stock
Transformers runs the probe in-engine:

```bash
pip install "transformers[serving]"
transformers serve Cactus-Compute/gemma-4-e2b-it-hybrid --trust-remote-code
```

Point any OpenAI client at `http://localhost:8000/v1`. The confidence arrives
**in-band** — the assistant content ends with `[[hybrid:confidence=0.7812]]`
(see `spec/confidence-transport.md`); the demo client strips and displays it:

```bash
cactus-hybrid --endpoint http://localhost:8000/v1
```

Python users get the structured value directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "Cactus-Compute/gemma-4-e2b-it-hybrid", trust_remote_code=True
)
sequences, confidence = model.generate_with_confidence(**inputs)
```

Caveats:
- `--continuous-batching` bypasses `generate()` — the probe will not run; keep
  it off.
- `--trust-remote-code` is required (standard Transformers mechanism; the code
  it trusts is in the model repo, reviewable there).

Status: **works once the HF repo ships** (source: `integrations/huggingface/`).
