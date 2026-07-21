"""End-to-end validation of the gemma-4-e2b-it-hybrid Hugging Face repo, offline.

Builds a tiny random-weight Gemma-4 causal LM (2 layers, hidden 1536 so the
real released probe npz applies, probe_layer overridden to 1), assembles the
hybrid repo with build_repo.py, loads it through
``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`` and
checks:

- plain ``generate`` returns a raw sequences tensor ending with the in-band
  trailer ``\\n[[hybrid:confidence=0.1234]]`` (parseable, 4 decimals, in [0,1]);
- the trailer is pushed through a ``streamer`` when one is passed;
- ``generate_with_confidence`` / ``return_confidence=True`` return the raw
  float and clean sequences;
- the torch probe matches an independent NumPy reference on the same captured
  layer states.

Run with the scratch venv:  <venv>/bin/python -m pytest tests/test_local_repo.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
INTEGRATION_DIR = HERE.parent
REPO_ROOT = INTEGRATION_DIR.parents[1]
BUILD_SCRIPT = INTEGRATION_DIR / "build_repo.py"

PROBE_CANDIDATES = (
    REPO_ROOT / "src" / "cactus_hybrid" / "assets" / "gemma_e2b_probe.npz",
    REPO_ROOT / "src" / "cactus_hybrid_demo" / "assets" / "gemma_e2b_probe.npz",
)

TRAILER_RE = re.compile(r"\n\[\[hybrid:confidence=(\d\.\d{4})\]\]$")

PROMPT = "hello world, how confident are you?"
MAX_NEW_TOKENS = 8
TINY_PROBE_LAYER = 1


def numpy_p_wrong(state: dict, hidden: np.ndarray) -> float:
    """Independent NumPy implementation of the probe contract."""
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
def probe_npz() -> Path:
    for candidate in PROBE_CANDIDATES:
        if candidate.exists():
            return candidate
    pytest.fail(f"probe npz not found in {[str(c) for c in PROBE_CANDIDATES]}")


@pytest.fixture(scope="session")
def probe_state(probe_npz):
    with np.load(probe_npz) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory) -> Path:
    """Tiny random-weight stock Gemma-4 causal LM + byte-level tokenizer."""
    from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
    from tokenizers import models as tok_models
    from transformers import PreTrainedTokenizerFast
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    base_dir = tmp_path_factory.mktemp("tiny-gemma4-base")
    torch.manual_seed(0)

    config = Gemma4TextConfig(
        vocab_size=512,
        hidden_size=1536,  # must match the released probe's feature size
        intermediate_size=256,
        num_hidden_layers=2,  # probe_layer < num_hidden_layers via --probe-layer 1
        num_attention_heads=2,
        head_dim=32,
        global_head_dim=32,
        num_key_value_heads=1,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=64,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    model = Gemma4ForCausalLM(config)
    model.eval()
    model.save_pretrained(base_dir)

    tok = Tokenizer(tok_models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=448,
        special_tokens=["<pad>", "<eos>", "<bos>"],  # ids 0/1/2 match the config
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        PROMPT,
        "the quick brown fox jumps over the lazy dog",
        "[[hybrid:confidence=0.1234]]",
        "0123456789 =.:[]",
    ]
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        model_max_length=256,
    )
    fast.save_pretrained(base_dir)
    return base_dir


@pytest.fixture(scope="session")
def built_repo(tiny_base, probe_npz, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("gemma-4-e2b-it-hybrid-repo")
    result = subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "--base", str(tiny_base),
            "--out", str(out),
            "--probe", str(probe_npz),
            "--probe-layer", str(TINY_PROBE_LAYER),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"build_repo.py failed:\n{result.stdout}\n{result.stderr}"
    return out


@pytest.fixture(scope="session")
def loaded(built_repo):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(built_repo)
    model = AutoModelForCausalLM.from_pretrained(built_repo, trust_remote_code=True)
    model.eval()
    return model, tokenizer


def encode_prompt(tokenizer):
    return tokenizer(PROMPT, return_tensors="pt")


def parse_trailer(text: str):
    match = TRAILER_RE.search(text)
    return None if match is None else float(match.group(1))


# --------------------------------------------------------------------------
# repo assembly
# --------------------------------------------------------------------------

def test_repo_layout(built_repo):
    for name in (
        "config.json",
        "model.safetensors",
        "configuration_gemma_4_e2b_it_hybrid.py",
        "modeling_gemma_4_e2b_it_hybrid.py",
        "README.md",
        "custom_generate/generate.py",
        "custom_generate/requirements.txt",
        "gemma_4_e2b_it_hybrid.py",  # mlx-lm single-file model (model_file)
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ):
        assert (built_repo / name).exists(), f"missing {name}"


def test_config_contents(built_repo):
    config = json.loads((built_repo / "config.json").read_text())
    assert config["model_type"] == "gemma-4-e2b-it-hybrid"
    assert config["architectures"] == ["Gemma4E2BItHybridForCausalLM"]
    assert config["auto_map"]["AutoConfig"].startswith("configuration_gemma_4_e2b_it_hybrid.")
    assert config["auto_map"]["AutoModelForCausalLM"].startswith("modeling_gemma_4_e2b_it_hybrid.")
    assert config["probe_layer"] == TINY_PROBE_LAYER
    assert config["probe_feature_size"] == 1536
    assert config["probe_max_tokens"] == 1024
    assert config["hidden_size"] == 1536
    assert config["num_hidden_layers"] == 2
    assert config["model_file"] == "gemma_4_e2b_it_hybrid.py"  # mlx-lm wiring


def test_model_loads_with_probe_weights(loaded, probe_state, tiny_base):
    from safetensors.torch import load_file

    model, _ = loaded
    assert type(model).__name__ == "Gemma4E2BItHybridForCausalLM"
    assert model.config.model_type == "gemma-4-e2b-it-hybrid"
    assert model.config.probe_layer == TINY_PROBE_LAYER

    # Probe weights are exactly the released npz.
    np.testing.assert_array_equal(
        model.handoff_probe.norm.weight.detach().numpy(), probe_state["norm.weight"]
    )
    np.testing.assert_array_equal(
        model.handoff_probe.attn_query.detach().numpy(), probe_state["attn_query"]
    )
    np.testing.assert_array_equal(
        model.handoff_probe.head[4].bias.detach().numpy(), probe_state["head.4.bias"]
    )

    # Base weights keep identical keys and values.
    base_weights = load_file(str(tiny_base / "model.safetensors"))
    key = "model.layers.0.self_attn.q_proj.weight"
    torch.testing.assert_close(model.state_dict()[key], base_weights[key])


# --------------------------------------------------------------------------
# generation + in-band trailer
# --------------------------------------------------------------------------

def test_plain_generate_appends_parseable_trailer(loaded):
    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)
    input_len = inputs["input_ids"].shape[-1]

    # No tokenizer kwarg: exercises the AutoTokenizer fallback inside generate.py.
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    assert isinstance(out, torch.Tensor), "default return must stay a plain sequences tensor"
    text = tokenizer.decode(out[0, input_len:], skip_special_tokens=True)
    confidence = parse_trailer(text)
    assert confidence is not None, f"no trailer in {text!r}"
    assert 0.0 <= confidence <= 1.0


def test_generate_with_tokenizer_kwarg_matches_serve_call(loaded):
    """transformers serve passes tokenizer=processor; trailer must survive."""
    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)
    input_len = inputs["input_ids"].shape[-1]

    sequences = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, tokenizer=tokenizer
    )
    generated_ids = sequences[0, input_len:]  # exactly what serve does
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    assert parse_trailer(text) is not None


def test_streamer_receives_trailer_then_end(loaded):
    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)

    class DummyStreamer:
        def __init__(self):
            self.puts = []
            self.ends = 0

        def put(self, value):
            self.puts.append(value.detach().clone())

        def end(self):
            self.ends += 1

    streamer = DummyStreamer()
    model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        streamer=streamer,
        tokenizer=tokenizer,
    )

    assert streamer.ends == 1, "end() must fire exactly once, after the trailer"
    assert len(streamer.puts) >= 2
    # First put is the prompt; the rest are generated tokens + trailer tokens.
    streamed_ids = torch.cat([t.reshape(-1) for t in streamer.puts[1:]])
    text = tokenizer.decode(streamed_ids, skip_special_tokens=True)
    assert parse_trailer(text) is not None, f"no trailer in streamed text {text!r}"


# --------------------------------------------------------------------------
# structured confidence APIs
# --------------------------------------------------------------------------

def test_generate_with_confidence_clean_sequences(loaded):
    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)
    input_len = inputs["input_ids"].shape[-1]

    sequences, confidence = model.generate_with_confidence(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
    )
    assert isinstance(confidence, float)
    assert 0.0 <= confidence <= 1.0
    assert model.last_confidence == confidence
    text = tokenizer.decode(sequences[0, input_len:], skip_special_tokens=True)
    assert "[[hybrid:" not in text

    # Greedy decoding is deterministic: plain generate must agree, and its
    # trailer must be the same value rounded to 4 decimals.
    plain = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    assert torch.equal(plain[:, : sequences.shape[1]], sequences)
    plain_text = tokenizer.decode(plain[0, input_len:], skip_special_tokens=True)
    trailer_confidence = parse_trailer(plain_text)
    assert trailer_confidence is not None
    assert abs(trailer_confidence - confidence) <= 5.1e-5


def test_return_confidence_rich_output(loaded):
    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)
    input_len = inputs["input_ids"].shape[-1]

    out = model.generate(
        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, return_confidence=True
    )
    assert isinstance(out.sequences, torch.Tensor)
    assert isinstance(out.confidence, float)
    assert 0.0 <= out.confidence <= 1.0
    assert out.trailer_text is not None and out.trailer_text.startswith("\n[[hybrid:confidence=")
    text = tokenizer.decode(out.sequences[0, input_len:], skip_special_tokens=True)
    assert "[[hybrid:" not in text, "rich output sequences must stay clean"


# --------------------------------------------------------------------------
# probe math parity
# --------------------------------------------------------------------------

def test_probe_matches_numpy_reference_on_captured_states(loaded, probe_state):
    from transformers.generation.utils import GenerationMixin

    model, tokenizer = loaded
    inputs = encode_prompt(tokenizer)
    input_len = inputs["input_ids"].shape[-1]

    with model.probe_capture() as rows:
        sequences = GenerationMixin.generate(
            model, **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
        )

    generated = sequences.shape[-1] - input_len
    assert generated >= 1
    assert len(rows) == generated, "one captured row per generated token"
    assert all(row.shape == (1, 1536) for row in rows)

    states = torch.cat(rows, dim=0)
    torch_p_wrong = model.handoff_probe.p_wrong(states, model.config.probe_max_tokens)
    ref_p_wrong = numpy_p_wrong(probe_state, states.numpy())
    assert abs(torch_p_wrong - ref_p_wrong) < 1e-5

    confidence = model.confidence_from_rows(rows)
    assert confidence is not None
    assert abs(confidence - (1.0 - ref_p_wrong)) < 1e-5
