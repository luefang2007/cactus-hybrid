"""Read the Cactus hybrid probe's confidence from MLX.

The hybrid Gemma-4-E2B checkpoint scores how likely its own answer is to be
wrong. Every answer comes back with a `confidence` between 0 and 1: high means
answer on-device, low means hand the question off to a bigger model.

    pip install mlx-lm
    python cactus_hybrid/mlx.py
"""

import os
import re
import sys

# `python cactus_hybrid/mlx.py` puts this folder first on sys.path, where this
# file (mlx.py) would shadow the real `mlx` package it imports — so drop it.
if os.path.basename(sys.path[0]) == "cactus_hybrid":
    sys.path.pop(0)

from mlx_lm import generate, load  # noqa: E402

THRESHOLD = 0.85
PROMPTS = [
    "What is the capital of France?",  # easy — should be confident
    "Prove that the halting problem is undecidable.",  # hard — should be unsure
]

model, tokenizer = load(
    "Cactus-Compute/gemma-4-e2b-it-hybrid-mlx",
    tokenizer_config={"trust_remote_code": True},
)


def ask(prompt: str) -> tuple[str, float]:
    """Answer `prompt` on-device; return (answer, confidence). Reused by hybrid.py."""
    messages = [{"role": "user", "content": prompt}]
    answer = generate(
        model,
        tokenizer,
        prompt=tokenizer.apply_chat_template(messages, add_generation_prompt=True),
        max_tokens=512,
    )
    confidence = model.last_confidence  # <-- the probe

    # This checkpoint reasons before answering; keep only the final answer.
    answer = re.split(r"<\|?channel\|?>", answer)[-1]
    answer = re.sub(r"^(thought|final)\b\s*", "", answer).strip()
    return answer, confidence


if __name__ == "__main__":
    for prompt in PROMPTS:
        answer, confidence = ask(prompt)
        verdict = "stays on-device" if confidence >= THRESHOLD else "hands off"
        print(f"\nQ: {prompt}")
        print(f"A: {answer}")
        print(f"   [confidence {confidence:.0%}] {verdict}")
