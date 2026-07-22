"""Read the Cactus hybrid probe's confidence from llama.cpp.

llama.cpp is C++, so the probe is a build-time patch to the engine rather than a
script (see ../patches/llama.cpp/README.md). Build the patched `llama-server` once
and point it at the GGUF; this file then just reads the `confidence` field the
patch adds to every response — the same `ask(prompt) -> (answer, confidence)` as
the other engines.

    ./patches/llama.cpp/install.sh    # build the patched server (once)
    llama-server -hf Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF:Q4_K_M --jinja
    python cactus_hybrid/llama.py

Set LLAMA_SERVER to point elsewhere (default http://localhost:8080).
"""

import json
import os
import urllib.request

SERVER = os.environ.get("LLAMA_SERVER", "http://localhost:8080")
THRESHOLD = 0.85
PROMPTS = [
    "What is the capital of France?",  # easy — should be confident
    "Prove that the halting problem is undecidable.",  # hard — should be unsure
]


def ask(prompt: str) -> tuple[str, float]:
    """Answer `prompt` on-device; return (answer, confidence). Reused by hybrid.py."""
    payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 512}
    request = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        data = json.load(response)
    answer = data["choices"][0]["message"]["content"].strip()
    confidence = data["confidence"]  # <-- the probe (added by the patched llama-server)
    return answer, confidence


if __name__ == "__main__":
    for prompt in PROMPTS:
        answer, confidence = ask(prompt)
        verdict = "stays on-device" if confidence >= THRESHOLD else "hands off"
        print(f"\nQ: {prompt}")
        print(f"A: {answer}")
        print(f"   [confidence {confidence:.0%}] {verdict}")
