"""Read the Cactus hybrid probe's confidence from llama.cpp.

llama.cpp is C++, so the probe is a build-time patch to the engine (see
../patches/llama.cpp/README.md). Build the patched server once, then run:

    ./patches/llama.cpp/install.sh
    python cactus_hybrid/llama.py

`ask(prompt)` returns (answer, confidence) like the other engines. If no server
is running it starts the one we built (and stops it on exit); set LLAMA_SERVER to
talk to a server you run yourself instead.
"""

import atexit
import json
import os
import subprocess
import time
import urllib.request

SERVER = os.environ.get("LLAMA_SERVER", "http://127.0.0.1:8080")
MODEL = "Cactus-Compute/gemma-4-e2b-it-hybrid-GGUF:Q4_K_M"
BUILT_SERVER = "patches/llama.cpp/upstream-from-patches/build/bin/llama-server"
THRESHOLD = 0.85
PROMPTS = [
    "What is the capital of France?",  # easy — should be confident
    "Prove that the halting problem is undecidable.",  # hard — should be unsure
]


def _running() -> bool:
    try:
        with urllib.request.urlopen(f"{SERVER}/health", timeout=1) as response:
            return response.status == 200
    except Exception:
        return False


def _start_server() -> None:
    """Start the server we built — by explicit path, never a stock one on PATH."""
    binary = os.path.join(os.path.dirname(__file__), "..", BUILT_SERVER)
    if not os.path.exists(binary):
        raise SystemExit("Build the server first: ./patches/llama.cpp/install.sh")
    print("starting llama-server…")
    server = subprocess.Popen(
        [binary, "-hf", MODEL, "--jinja"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(server.terminate)
    while not _running():
        if server.poll() is not None:
            raise SystemExit("llama-server exited — run it by hand to see why.")
        time.sleep(1)


# Start a server unless you brought your own (LLAMA_SERVER) or one is already up.
if "LLAMA_SERVER" not in os.environ and not _running():
    _start_server()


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
    confidence = data["confidence"]  # <-- the probe (added by the patched server)
    return answer, confidence


if __name__ == "__main__":
    for prompt in PROMPTS:
        answer, confidence = ask(prompt)
        verdict = "stays on-device" if confidence >= THRESHOLD else "hands off"
        print(f"\nQ: {prompt}")
        print(f"A: {answer}")
        print(f"   [confidence {confidence:.0%}] {verdict}")
