# Conformance

Two layers keep every engine honest about the probe:

**Reference conformance (`pytest`)** — pins the released checkpoint's exact
behavior. `test_probe_reference.py` locks the reference implementation to
golden `p_wrong` values computed from `gemma_e2b_probe.npz` with seeded
inputs; engine implementations (llama.cpp C++ probe, vLLM torch probe, HF
modeling code) each carry their own test comparing against the same math with
tolerance `1e-4`. `test_confidence_transport.py` and `test_client.py` pin the
wire formats from `spec/confidence-transport.md`.

**Live-endpoint check (`check_endpoint.py`)** — point it at any running
engine to verify a confidence signal actually arrives through a spec'd
transport:

```bash
python conformance/check_endpoint.py http://localhost:8080/v1
```

Tolerances: the probe head is float32 everywhere, so implementations must
match the reference within `1e-4` on identical inputs. End-to-end confidences
still differ across engines because quantized *trunk* activations differ
(CQ4 vs Q4 GGUF vs bf16); per-engine calibration of the 0.85 threshold is a
release-checklist item, tracked with pinned golden prompts once weights ship.
