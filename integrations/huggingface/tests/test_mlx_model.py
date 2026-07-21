"""Validation of the single-file mlx-lm model (Apple Silicon, mlx venv only).

Builds a tiny random-weight gemma-4-e2b-it-hybrid MLX model (2 layers, hidden 1536 so
the released probe npz applies, probe_layer=1), loads the real probe weights,
drives ``mlx_lm.generate_step`` and checks that ``model.last_confidence``
matches an independent NumPy reference on the captured layer states.

Run with the mlx scratch venv:  <venv>/bin/python -m pytest tests/test_mlx_model.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

HERE = Path(__file__).resolve().parent
INTEGRATION_DIR = HERE.parent
REPO_ROOT = INTEGRATION_DIR.parents[1]
MODEL_FILE = INTEGRATION_DIR / "mlx" / "gemma_4_e2b_it_hybrid.py"

PROBE_CANDIDATES = (
    REPO_ROOT / "src" / "cactus_hybrid" / "assets" / "gemma_e2b_probe.npz",
    REPO_ROOT / "src" / "cactus_hybrid_demo" / "assets" / "gemma_e2b_probe.npz",
)

TINY_CONFIG = {
    "model_type": "gemma-4-e2b-it-hybrid",
    "vocab_size": 512,
    "hidden_size": 1536,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "head_dim": 32,
    "global_head_dim": 32,
    "num_key_value_heads": 1,
    "num_kv_shared_layers": 0,
    "hidden_size_per_layer_input": 0,
    "sliding_window": 64,
    "sliding_window_pattern": 2,
    "max_position_embeddings": 256,
    "use_double_wide_mlp": False,
    "tie_word_embeddings": True,
    "probe_layer": 1,
    "probe_feature_size": 1536,
    "probe_max_tokens": 1024,
    "ignored_extra_key": "must be dropped by from_dict",
}


def numpy_p_wrong(state: dict, hidden: np.ndarray) -> float:
    x = hidden.astype(np.float32)[:1024]
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(var + 1e-5)
    x = x * state["norm.weight"] + state["norm.bias"]
    p = np.maximum(x @ state["proj.weight"].T + state["proj.bias"], 0.0)
    s = p @ state["attn_query"] / np.sqrt(p.shape[-1])
    s -= s.max()
    w = np.exp(s)
    w /= w.sum()
    pooled = w @ p
    h = np.maximum(state["head.0.weight"] @ pooled + state["head.0.bias"], 0.0)
    h = np.maximum(state["head.2.weight"] @ h + state["head.2.bias"], 0.0)
    logit = (state["head.4.weight"] @ h + state["head.4.bias"]).item()
    return float(1.0 / (1.0 + np.exp(-logit)))


@pytest.fixture(scope="session")
def arch():
    """Import mlx/gemma_4_e2b_it_hybrid.py the way mlx_lm's model_file loader does."""
    spec = importlib.util.spec_from_file_location("custom_model", MODEL_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["custom_model"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def probe_state():
    for candidate in PROBE_CANDIDATES:
        if candidate.exists():
            with np.load(candidate) as z:
                return {k: z[k].astype(np.float32) for k in z.files}
    pytest.fail(f"probe npz not found in {[str(c) for c in PROBE_CANDIDATES]}")


@pytest.fixture(scope="session")
def model(arch, probe_state):
    mx.random.seed(0)
    args = arch.ModelArgs.from_dict(TINY_CONFIG)
    model = arch.Model(args)
    probe_weights = [
        (f"handoff_probe.{key}", mx.array(value)) for key, value in probe_state.items()
    ]
    model.load_weights(probe_weights, strict=False)
    mx.eval(model.parameters())
    return model


def test_model_file_conventions(arch, model):
    """mlx_lm.utils.load_model requires module-level Model and ModelArgs."""
    assert hasattr(arch, "Model") and hasattr(arch, "ModelArgs")
    assert model.args.probe_layer == 1
    assert model.args.model_type == "gemma-4-e2b-it-hybrid"
    assert not hasattr(model.args, "ignored_extra_key")

    from mlx.utils import tree_flatten

    keys = {k for k, _ in tree_flatten(model.parameters())}
    for probe_key in (
        "handoff_probe.norm.weight",
        "handoff_probe.proj.bias",
        "handoff_probe.attn_query",
        "handoff_probe.head.0.weight",
        "handoff_probe.head.4.bias",
    ):
        assert probe_key in keys, f"missing {probe_key}"
    # Base tower keys unchanged; capture state stays out of the tree.
    assert "model.layers.1.self_attn.q_proj.weight" in keys
    assert not any("_probe_state" in k or "probe_rows" in k for k in keys)
    # sanitize passes probe tensors through untouched.
    sanitized = model.sanitize({"handoff_probe.norm.weight": mx.zeros((1536,))})
    assert "handoff_probe.norm.weight" in sanitized


def test_quant_predicate_excludes_probe(model):
    """mlx_lm.convert consults model.quant_predicate: probe must stay fp."""
    predicate = model.quant_predicate
    assert predicate("handoff_probe.proj", model.handoff_probe.proj) is False
    assert predicate("handoff_probe.head.2", model.handoff_probe.head[2]) is False
    assert predicate("handoff_probe.head.4", model.handoff_probe.head[4]) is False
    assert predicate("model.layers.0.mlp.gate_proj", model.model.layers[0].mlp.gate_proj) is True


def test_sanitize_drops_unused_shared_kv(arch):
    """HF checkpoints ship k/v tensors for KV-shared layers; the mlx tree
    builds no modules there, so sanitize must drop them (strict load)."""
    cfg = dict(TINY_CONFIG, num_kv_shared_layers=1, sliding_window_pattern=1)
    m = arch.Model(arch.ModelArgs.from_dict(cfg))
    weights = {
        "model.layers.0.self_attn.k_proj.weight": mx.zeros((32, 1536)),
        "model.layers.1.self_attn.k_proj.weight": mx.zeros((32, 1536)),
        "model.layers.1.self_attn.v_proj.weight": mx.zeros((32, 1536)),
        "model.layers.1.self_attn.k_norm.weight": mx.zeros((32,)),
        "handoff_probe.norm.weight": mx.zeros((1536,)),
    }
    out = m.sanitize(weights)
    assert "model.layers.0.self_attn.k_proj.weight" in out  # non-shared kept
    assert "handoff_probe.norm.weight" in out
    assert not any(".layers.1.self_attn." in k for k in out)


def test_generate_step_confidence_matches_numpy(model, probe_state):
    from mlx_lm.generate import generate_step

    prompt = mx.array([3, 7, 11, 19, 23, 31, 37, 41, 43])  # > 2 tokens
    max_tokens = 6

    tokens = [token for token, _ in generate_step(prompt, model, max_tokens=max_tokens)]
    assert len(tokens) == max_tokens

    rows = model._probe_state.rows
    # generate_step pipelines one forward ahead: one lookahead row at the end.
    assert len(rows) == max_tokens + 1
    assert all(row.shape == (1, 1536) for row in rows)

    states = np.asarray(
        mx.concatenate(list(rows)[:max_tokens], axis=0).astype(mx.float32)
    )
    ref_confidence = 1.0 - numpy_p_wrong(probe_state, states)

    confidence = model.last_confidence  # drops the lookahead row
    assert confidence is not None
    assert 0.0 <= confidence <= 1.0
    assert abs(confidence - ref_confidence) < 1e-5
    assert model.confidence(num_tokens=max_tokens) == pytest.approx(confidence, abs=1e-7)


def test_reset_between_generations(model):
    from mlx_lm.generate import generate_step

    prompt = mx.array([5, 9, 13, 17, 21])
    for token, _ in generate_step(prompt, model, max_tokens=3):
        pass
    first_rows = len(model._probe_state.rows)
    assert first_rows == 4  # 3 tokens + lookahead

    # A fresh generation must reset the buffer, not extend it.
    for token, _ in generate_step(prompt, model, max_tokens=2):
        pass
    assert len(model._probe_state.rows) == 3  # 2 tokens + lookahead

    model.reset_probe()
    assert model.last_confidence is None
