"""CPU-only validation of the pure-torch handoff probe against a NumPy
reference implementation (mirroring the normative implementation in
src/cactus_hybrid/probe.py) using the released checkpoint npz and random
inputs. No vllm required.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from gemma_4_e2b_it_hybrid_vllm.probe import MAX_PROBE_ROWS, HandoffProbe

# --- Locate the released probe checkpoint -------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[4]
_NPZ_CANDIDATES = [
    Path(p)
    for p in [
        os.environ.get("GEMMA_E2B_PROBE_NPZ", ""),
        _REPO_ROOT / "src" / "cactus_hybrid" / "assets" / "gemma_e2b_probe.npz",
        _REPO_ROOT / "src" / "cactus_hybrid_demo" / "assets" / "gemma_e2b_probe.npz",
    ]
    if p
]

NPZ_KEYS = {
    "norm.weight",
    "norm.bias",
    "proj.weight",
    "proj.bias",
    "attn_query",
    "head.0.weight",
    "head.0.bias",
    "head.2.weight",
    "head.2.bias",
    "head.4.weight",
    "head.4.bias",
}


def _find_npz() -> Path:
    for candidate in _NPZ_CANDIDATES:
        if candidate.is_file():
            return candidate
    pytest.skip(f"gemma_e2b_probe.npz not found in {_NPZ_CANDIDATES}")


@pytest.fixture(scope="module")
def npz_path() -> Path:
    return _find_npz()


@pytest.fixture(scope="module")
def npz_state(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}


@pytest.fixture(scope="module")
def probe(npz_path: Path) -> HandoffProbe:
    return HandoffProbe.from_npz(str(npz_path))


# --- NumPy reference (the probe contract, verbatim) ---------------------


def reference_p_wrong(state: dict[str, np.ndarray], hidden: np.ndarray) -> float:
    x = np.asarray(hidden, dtype=np.float32)[:MAX_PROBE_ROWS]
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    x = (x - mean) / np.sqrt(variance + 1e-5)
    x = x * state["norm.weight"] + state["norm.bias"]
    p = np.maximum(x @ state["proj.weight"].T + state["proj.bias"], 0.0)
    scores = p @ state["attn_query"] / math.sqrt(p.shape[-1])
    scores = scores - scores.max()
    weights = np.exp(scores)
    weights = weights / weights.sum()
    pooled = weights @ p
    h = np.maximum(state["head.0.weight"] @ pooled + state["head.0.bias"], 0.0)
    h = np.maximum(state["head.2.weight"] @ h + state["head.2.bias"], 0.0)
    logit = float((state["head.4.weight"] @ h + state["head.4.bias"]).item())
    return float(1.0 / (1.0 + np.exp(-logit)))


def _random_hidden(rng: np.random.Generator, rows: int, hidden: int) -> np.ndarray:
    # Realistic magnitude for a residual stream (LayerNorm makes the probe
    # scale-invariant up to eps, but keep it honest).
    return (rng.standard_normal((rows, hidden)) * 30.0).astype(np.float32)


# --- Tests ---------------------------------------------------------------


def test_npz_keys_match_state_dict(npz_state, probe):
    assert set(npz_state) == NPZ_KEYS
    assert set(probe.state_dict()) == NPZ_KEYS
    for key, value in npz_state.items():
        torch.testing.assert_close(
            probe.state_dict()[key],
            torch.from_numpy(value),
            rtol=0,
            atol=0,
        )


def test_expected_shapes(npz_state):
    assert npz_state["norm.weight"].shape == (1536,)
    assert npz_state["proj.weight"].shape == (32, 1536)
    assert npz_state["attn_query"].shape == (32,)
    assert npz_state["head.0.weight"].shape == (128, 32)
    assert npz_state["head.2.weight"].shape == (64, 128)
    assert npz_state["head.4.weight"].shape == (1, 64)


@pytest.mark.parametrize("rows", [1, 2, 7, 33, 257, 1024])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p_wrong_matches_numpy_reference(npz_state, probe, rows, seed):
    rng = np.random.default_rng(seed * 1000 + rows)
    hidden = _random_hidden(rng, rows, probe.hidden_size)
    expected = reference_p_wrong(npz_state, hidden)
    actual = float(probe.p_wrong(torch.from_numpy(hidden)))
    assert 0.0 <= actual <= 1.0
    assert actual == pytest.approx(expected, abs=1e-5)


def test_row_cap_at_1024(npz_state, probe):
    rng = np.random.default_rng(42)
    hidden = _random_hidden(rng, 1500, probe.hidden_size)
    full = float(probe.p_wrong(torch.from_numpy(hidden)))
    capped = float(probe.p_wrong(torch.from_numpy(hidden[:MAX_PROBE_ROWS])))
    assert full == capped
    assert full == pytest.approx(reference_p_wrong(npz_state, hidden), abs=1e-5)


def test_split_equals_monolithic(probe):
    """features() + p_wrong_from_features() (the incremental path used by
    the vLLM integration) must equal the monolithic p_wrong()."""
    rng = np.random.default_rng(7)
    hidden = torch.from_numpy(_random_hidden(rng, 100, probe.hidden_size))
    monolithic = float(probe.p_wrong(hidden))
    # Incremental: frontend in three chunks, finalization once.
    chunks = [probe.features(part) for part in hidden.split([13, 50, 37])]
    incremental = float(probe.p_wrong_from_features(torch.cat(chunks)))
    assert incremental == monolithic


def test_confidence_is_complement(probe):
    rng = np.random.default_rng(3)
    hidden = torch.from_numpy(_random_hidden(rng, 16, probe.hidden_size))
    assert probe.confidence(hidden) == pytest.approx(
        1.0 - float(probe.p_wrong(hidden)), abs=1e-7
    )


def test_bf16_input_is_cast_to_fp32(probe):
    rng = np.random.default_rng(11)
    hidden = torch.from_numpy(_random_hidden(rng, 8, probe.hidden_size))
    bf16 = hidden.to(torch.bfloat16)
    # The frontend must upcast before any math: feeding bf16 or the
    # fp32-rounded equivalent must be bit-identical.
    torch.testing.assert_close(
        probe.features(bf16), probe.features(bf16.float()), rtol=0, atol=0
    )


def test_random_weights_against_reference():
    """Math check independent of the released checkpoint."""
    torch.manual_seed(123)
    probe = HandoffProbe(hidden_size=64, feature_size=8)
    for parameter in probe.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    state = {k: v.numpy() for k, v in probe.state_dict().items()}
    rng = np.random.default_rng(9)
    hidden = _random_hidden(rng, 21, 64)
    expected = reference_p_wrong(state, hidden)
    actual = float(probe.p_wrong(torch.from_numpy(hidden)))
    assert actual == pytest.approx(expected, abs=1e-6)


def test_empty_input_raises(probe):
    with pytest.raises(ValueError):
        probe.p_wrong(torch.zeros((0, probe.hidden_size)))
