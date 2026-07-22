"""Read the Cactus hybrid probe's confidence from Transformers.

The hybrid Gemma-4-E2B checkpoint scores how likely its own answer is to be
wrong. Every answer comes back with a `confidence` between 0 and 1: high means
answer on-device, low means hand the question off to a bigger model.

    pip install "transformers>=5.5.4,<5.6" torch accelerate
    python cactus_hybrid/transformers.py
"""

import os
import re
import sys

# `python cactus_hybrid/transformers.py` puts this folder first on sys.path, where
# this file would shadow the real `transformers` package it imports — so drop it.
if os.path.basename(sys.path[0]) == "cactus_hybrid":
    sys.path.pop(0)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL = "Cactus-Compute/gemma-4-e2b-it-hybrid"
THRESHOLD = 0.85
PROMPTS = [
    "What is the capital of France?",  # easy — should be confident
    "Prove that the halting problem is undecidable.",  # hard — should be unsure
]

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, trust_remote_code=True, torch_dtype="auto", device_map="auto"
)


def ask(prompt: str) -> tuple[str, float]:
    """Answer `prompt` on-device; return (answer, confidence). Reused by hybrid.py."""
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    out = model.generate(**inputs, return_confidence=True, max_new_tokens=512)
    confidence = out.confidence  # <-- the probe

    generated = out.sequences[0][inputs["input_ids"].shape[-1] :]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    # the checkpoint echoes its confidence as a trailing tag; drop it
    answer = re.sub(r"\s*\[\[hybrid:confidence=[0-9.]+\]\]\s*$", "", answer).strip()
    return answer, confidence


if __name__ == "__main__":
    for prompt in PROMPTS:
        answer, confidence = ask(prompt)
        verdict = "stays on-device" if confidence >= THRESHOLD else "hands off"
        print(f"\nQ: {prompt}")
        print(f"A: {answer}")
        print(f"   [confidence {confidence:.0%}] {verdict}")
