"""Read the Cactus hybrid probe's confidence from Cactus.

The hybrid Gemma-4-E2B checkpoint scores how likely its own answer is to be
wrong. Every answer comes back with a `confidence` between 0 and 1: high means
answer on-device, low means hand the question off to a bigger model.

    pip install cactus-compute
    python cactus_hybrid/cactus.py
"""

import json
import os
import sys

# `python cactus_hybrid/cactus.py` puts this folder first on sys.path, where this
# file (cactus.py) would shadow the real `cactus` package it imports — so drop it.
if os.path.basename(sys.path[0]) == "cactus_hybrid":
    sys.path.pop(0)

from cactus.bindings.cactus import cactus_complete, cactus_init, cactus_reset  # noqa: E402
from cactus.cli.download import download_bundle  # noqa: E402

THRESHOLD = 0.85
PROMPTS = [
    "What is the capital of France?",  # easy — should be confident
    "Prove that the halting problem is undecidable.",  # hard — should be unsure
]

handle = cactus_init(str(download_bundle("Cactus-Compute/gemma-4-E2B-it")))


def ask(prompt: str) -> tuple[str, float]:
    """Answer `prompt` on-device; return (answer, confidence). Reused by hybrid.py."""
    cactus_reset(handle)
    messages = [{"role": "user", "content": prompt}]
    # auto_handoff off → return the raw probe score instead of self-escalating
    options = json.dumps({"max_tokens": 512, "auto_handoff": False})
    result = cactus_complete(handle, messages, options, None, lambda *_: None)
    confidence = result["confidence"]  # <-- the probe
    answer = result["response"].strip()
    return answer, confidence


if __name__ == "__main__":
    for prompt in PROMPTS:
        answer, confidence = ask(prompt)
        verdict = "stays on-device" if confidence >= THRESHOLD else "hands off"
        print(f"\nQ: {prompt}")
        print(f"A: {answer}")
        print(f"   [confidence {confidence:.0%}] {verdict}")
