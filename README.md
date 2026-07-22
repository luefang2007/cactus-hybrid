# Cactus Hybrid Demo

A small, on-device model is fast and private — but sometimes wrong. The Cactus
hybrid **Gemma 4 E2B** checkpoint is trained to *know when it's wrong*: alongside
each answer it reports a **confidence** between 0 and 1. Answer on-device when
confidence is high; hand the question off to a bigger cloud model when it's low.

```text
you › What is the capital of France?
[on-device · 100%] The capital of France is Paris.

you › Prove that the halting problem is undecidable.
[on-device · 39%] Suppose a decider H exists…
[cloud] To show the halting problem is undecidable, reduce from…
```

`hybrid.py` runs this on four engines — Cactus, Transformers, llama.cpp, and
MLX — all reading the same confidence.

## Setup

Create a virtual environment and install everything at once:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To enable the cloud handoff, set an OpenRouter key (without one, the demo runs
on-device only and still shows confidence):

```bash
export OPENROUTER_API_KEY=...
```

## Usage

Ask anything through `hybrid.py`, choosing the engine with `--engine` (default
`cactus`):

### Cactus

```bash
python hybrid.py --engine cactus
```

Integration: [`cactus_hybrid/cactus.py`](cactus_hybrid/cactus.py).

### Transformers

```bash
python hybrid.py --engine transformers
```

Integration: [`cactus_hybrid/transformers.py`](cactus_hybrid/transformers.py).

### llama.cpp

llama.cpp is C++, so its probe is a patch you compile into the engine. Build the
patched `llama-server` once, run it, then point `hybrid.py` at it:

```bash
./patches/llama.cpp/install.sh        # build the patched server (once)
llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF:Q4_K_M --jinja
python hybrid.py --engine llama.cpp
```

Integration: [`cactus_hybrid/llama.py`](cactus_hybrid/llama.py). The patch lives in
[`patches/llama.cpp/`](patches/llama.cpp).

### MLX

```bash
python hybrid.py --engine mlx
```

Integration: [`cactus_hybrid/mlx.py`](cactus_hybrid/mlx.py).

## How it works

A small **probe** rides inside the checkpoint: it reads one of the model's
intermediate layers and predicts how likely the answer is to be wrong, which the
demo reports as `confidence`. Below `0.85` (the default threshold), `hybrid.py`
hands off. The number is read straight from the result — never parsed out of the
answer text.

MIT-licensed. Gemma model use is subject to the Gemma terms.
