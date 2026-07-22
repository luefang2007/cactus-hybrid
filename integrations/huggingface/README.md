# Hugging Face integration for gemma-4-e2b-it-hybrid

Everything needed to publish and run `Cactus-Compute/gemma-4-e2b-it-hybrid`
(google/gemma-4-E2B-it + the handoff probe, `confidence = 1 - p_wrong`) with
**stock** engine commands: `transformers serve` / `transformers chat` /
`AutoModelForCausalLM`, plus a single-file `mlx-lm` model.

## Artifact map

| Path | What it is |
|---|---|
| `gemma-4-e2b-it-hybrid/` | Files destined **verbatim** for the HF model-repo root |
| `gemma-4-e2b-it-hybrid/configuration_gemma_4_e2b_it_hybrid.py` | `Gemma4E2BItHybridConfig` — subclasses the stock `Gemma4TextConfig`; `model_type "gemma-4-e2b-it-hybrid"`; probe hyperparams (`probe_layer=28`, `probe_feature_size=1536`, `probe_max_tokens=1024`, `probe_proj_dim=32`); `probe_layer` is configurable (tests use 1) |
| `gemma-4-e2b-it-hybrid/modeling_gemma_4_e2b_it_hybrid.py` | `Gemma4E2BItHybridForCausalLM` — subclasses the stock `Gemma4ForCausalLM`; probe under the `handoff_probe.*` weight prefix (base keys unchanged); forward-hook capture of layer-`probe_layer` outputs (one `[1, hidden]` row per decode step, never the full hidden-state stack); public `generate_with_confidence(...) -> (sequences, confidence)` |
| `gemma-4-e2b-it-hybrid/custom_generate/generate.py` | Hub `custom_generate` override: stock decode loop, computes confidence, default return stays a **plain sequences tensor** (required by `transformers serve`), appends the in-band trailer `\n[[hybrid:confidence=0.7812]]` to the sequences and pushes it through the `streamer` when one is passed; `return_confidence=True` returns a rich output with the raw float; `emit_trailer=False` opts out |
| `gemma-4-e2b-it-hybrid/custom_generate/requirements.txt` | `transformers>=5,<6` |
| `gemma-4-e2b-it-hybrid/config.json.template` | auto_map (AutoConfig + AutoModelForCausalLM), `architectures ["Gemma4E2BItHybridForCausalLM"]`, model_type, probe params, `"model_file": "gemma_4_e2b_it_hybrid.py"` (mlx-lm wiring); remaining fields merged from the base config at build time |
| `gemma-4-e2b-it-hybrid/README.md` | The HF model card (serve/chat usage, Python usage, trailer format, `--continuous-batching` limitation) |
| `mlx/gemma_4_e2b_it_hybrid.py` | Single-file `mlx-lm` model (`model_file` mechanism, mlx-lm >= 0.30.1): `ModelArgs.from_dict` + `Model` wrapping `mlx_lm.models.gemma4_text`, per-step layer capture, `model.last_confidence`. No trailer — a Model cannot inject tokens; HTTP transport is `cactus-mlx-server` (`src/cactus_hybrid/mlx_server.py`). Copied into the built repo root and referenced by config.json's `model_file` |
| `build_repo.py` | Assembles a local HF repo dir: merges the probe npz into safetensors as `handoff_probe.*`, writes `config.json` from template + base config, copies code/custom_generate/tokenizer/chat template and the mlx `model_file`; `--push <repo_id>` guarded behind `HF_TOKEN` |
| `tests/test_local_repo.py` | End-to-end offline validation of the transformers repo (see below) |
| `tests/test_mlx_model.py` | Validation of the mlx-lm single-file model (Apple Silicon only) |

## Test status

All green as of 2026-07-22 on macOS / Python 3.12.13:

- `tests/test_local_repo.py` — **9 passed** against `transformers==5.5.4`,
  `torch 2.13.0`, `numpy 2.5.1` (CPU only, no gated downloads).
- `tests/test_mlx_model.py` — **3 passed** against `mlx-lm 0.31.3` / `mlx 0.32.0`.

## Running the validation

No gated Gemma weights are downloaded: the tests build a tiny random-weight
stock Gemma-4 (2 layers, hidden 1536 so the **real released probe npz**
applies, `--probe-layer 1`), assemble the repo with `build_repo.py`, and load
it via `AutoModelForCausalLM.from_pretrained(local_dir, trust_remote_code=True)`.

```bash
# transformers side (any platform, CPU)
python3 -m venv /tmp/hfenv
/tmp/hfenv/bin/pip install "transformers==5.5.4" torch numpy safetensors accelerate pytest
cd integrations/huggingface
/tmp/hfenv/bin/python -m pytest tests/test_local_repo.py -q

# mlx side (Apple Silicon)
python3 -m venv /tmp/mlxenv
/tmp/mlxenv/bin/pip install "mlx-lm>=0.30.1" pytest
/tmp/mlxenv/bin/python -m pytest tests/test_mlx_model.py -q
```

Covered: repo assembly; remote-code load; plain `generate` returning a raw
tensor whose decode ends with a parseable 4-decimal trailer (with and without
the `tokenizer=` kwarg that `transformers serve` passes); trailer pushed
through a `streamer` before a single `end()`; `generate_with_confidence` and
`return_confidence=True` returning a raw float in `[0, 1]` with clean
sequences; probe math parity with an independent NumPy reference on the same
captured states; mlx capture/reset semantics incl. `generate_step`'s one-step
lookahead.

## Building the real repo (not run here)

```bash
python build_repo.py --base google/gemma-4-E2B-it --out ./gemma-4-e2b-it-hybrid-repo
# optional upload (requires HF_TOKEN):
HF_TOKEN=... python build_repo.py --base ... --out ... --push Cactus-Compute/gemma-4-e2b-it-hybrid
```

The probe checkpoint is auto-detected from `src/cactus_hybrid/assets/` or
`src/cactus_hybrid_demo/assets/` (`--probe` to override).

## Known limitations / notes

- `transformers serve --continuous-batching` bypasses `generate()` entirely,
  so no probe runs and no trailer is emitted (documented in the model card).
- The probe contract covers single-sequence decoding only; batch > 1, beam
  search and assisted decoding fall back to stock behavior (confidence `None`,
  no trailer).
- MLX: no in-band trailer (a `Model` cannot inject tokens); use
  `model.last_confidence` / `model.confidence(num_tokens=N)`, or serve over
  HTTP with `cactus-mlx-server` (structured `confidence` field; see
  `quickstarts/mlx.md`). Speculative decoding is unsupported; prompts of
  exactly 2 tokens leave one extra leading row in the capture buffer (see the
  file docstring).
- `build_repo.py` handles both flat causal-LM checkpoints (validated in tests)
  and multimodal checkpoints with `text_config` (language tower remapped,
  vision/audio dropped — best effort, not exercised against the gated real
  checkpoint).
