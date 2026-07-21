"""Live-endpoint conformance check.

Run against any engine serving gemma-4-e2b-it-hybrid:

    python conformance/check_endpoint.py http://localhost:8080/v1

Verifies that the endpoint answers, that a confidence signal arrives through
one of the spec'd transports, and that the value is sane. Engine-level golden
prompts (pinning exact confidences per engine build) require the released
weights and live in the release checklist, not here.
"""

from __future__ import annotations

import sys

from cactus_hybrid.client import ChatEndpoint

PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Explain, step by step, why the halting problem is undecidable.",
]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    endpoint = ChatEndpoint(sys.argv[1])
    model = endpoint.discover_model()
    print(f"endpoint: {sys.argv[1]}  model: {model}")
    failures = 0
    for prompt in PROMPTS:
        reply = endpoint.stream([{"role": "user", "content": prompt}], lambda ch, tx: None)
        status = "ok"
        if not reply.answer:
            status, failures = "FAIL: empty answer", failures + 1
        elif reply.confidence is None:
            status, failures = "FAIL: no confidence signal (plain model?)", failures + 1
        elif not 0.0 <= reply.confidence <= 1.0:
            status, failures = f"FAIL: confidence out of range ({reply.confidence})", failures + 1
        conf = "—" if reply.confidence is None else f"{reply.confidence:.4f}"
        print(f"  [{conf}] {prompt[:50]!r}: {status}")
    print("PASS" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
