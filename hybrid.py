"""Ask anything — Cactus Hybrid answers on-device and escalates to the cloud when unsure.

Reuses the per-engine probe integrations in `cactus_hybrid/`: it gets a local
answer plus its confidence, and when confidence is below the threshold it hands
the question off to a bigger cloud model. See the README for setup.

    python hybrid.py --engine cactus
    python hybrid.py --engine mlx

Type a question and get an answer; "exit" or Ctrl-D to quit.
"""

import argparse
import importlib
import json
import os
import urllib.request

# CLI engine name → module in cactus_hybrid/ (llama.cpp's client module is llama.py)
ENGINES = {
    "cactus": "cactus",
    "transformers": "transformers",
    "llama.cpp": "llama",
    "mlx": "mlx",
}


def cloud(prompt: str, model: str) -> str:
    """Answer with a cloud model over any OpenAI-compatible endpoint (OpenRouter)."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return "(set OPENROUTER_API_KEY to get a real cloud answer here)"
    endpoint = os.environ.get("CLOUD_ENDPOINT", "https://openrouter.ai/api/v1")
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--engine", choices=ENGINES, default="cactus", help="on-device engine"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.85, help="hand off below this confidence"
    )
    parser.add_argument(
        "--cloud-model", default="moonshotai/kimi-k2.5", help="model to escalate to"
    )
    args = parser.parse_args()

    print(f"Loading {args.engine}…")
    # reuse the per-engine integration file
    try:
        engine = importlib.import_module(f"cactus_hybrid.{ENGINES[args.engine]}")
    except ImportError as exc:
        raise SystemExit(
            f"{args.engine} isn't installed ({exc}). "
            "See the README setup, or pick another --engine."
        ) from exc

    print(
        f"Ask me anything — {args.engine} answers on-device and hands off below "
        f"{args.threshold:.0%}. Type 'exit' or Ctrl-D to quit."
    )
    while True:
        try:
            prompt = input("\nyou › ").strip()
        except EOFError:
            break
        if not prompt or prompt.lower() in {"exit", "quit"}:
            break
        try:
            answer, confidence = engine.ask(prompt)
        except Exception as exc:  # e.g. llama needs its server running
            print(f"[error] {exc}")
            continue
        print(f"[on-device · {confidence:.0%}] {answer}")
        if confidence < args.threshold:
            print(f"[cloud] {cloud(prompt, args.cloud_model)}")


if __name__ == "__main__":
    main()
