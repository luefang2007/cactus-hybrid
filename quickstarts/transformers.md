# Transformers

The model repo ships its own architecture code (Hub remote code), so stock
Transformers runs the probe in-engine:

```bash
pip install "transformers[serving]"
transformers serve Cactus-Compute/gemma-4-e2b-it-hybrid --trust-remote-code
```

> **Known upstream blocker (verified on 5.5.4 and main):** `transformers
> serve` resolves architectures via `getattr(transformers, ...)` with no
> remote-code fallback, so it currently exits at startup for any
> `trust_remote_code` model. Everything downstream of that one lookup works
> (verified end to end with the resolution patched: trailer arrives through
> real SSE, streaming and non-streaming). Needs a small upstream PR adding an
> `AutoModelForCausalLM` fallback in `cli/serving/model_manager.py`; the
> Python API below is unaffected and works today.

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

Status: **Python API works once the HF repo ships**; the serve path
additionally needs the small upstream Transformers fix described above
(source: `integrations/huggingface/`).
