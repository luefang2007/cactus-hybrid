"""`cactus-hybrid` — attach the hybrid handoff demo to any OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import os
import sys

import httpx

from . import config
from .chat import run_chat
from .client import ChatEndpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cactus-hybrid",
        description=(
            "Chat against a locally served Cactus-Compute/gemma-4-e2b-it-hybrid endpoint, "
            "showing handoff confidence and escalating to cloud below the threshold."
        ),
    )
    parser.add_argument(
        "--endpoint",
        default=config.DEFAULT_LOCAL_ENDPOINT,
        help=f"local OpenAI-compatible base URL (default: {config.DEFAULT_LOCAL_ENDPOINT})",
    )
    parser.add_argument("--model", default=None, help="model id (default: first from /v1/models)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_THRESHOLD,
        help=f"handoff below this confidence (default: {config.DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--cloud-endpoint",
        default=config.DEFAULT_CLOUD_ENDPOINT,
        help=f"cloud OpenAI-compatible base URL (default: {config.DEFAULT_CLOUD_ENDPOINT})",
    )
    parser.add_argument(
        "--cloud-model",
        default=config.DEFAULT_CLOUD_MODEL,
        help=f"cloud model id (default: {config.DEFAULT_CLOUD_MODEL})",
    )
    parser.add_argument("--no-cloud", action="store_true", help="never hand off")
    parser.add_argument("--prompt", default=None, help="one-shot prompt instead of a REPL")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    local = ChatEndpoint(args.endpoint, model=args.model)
    cloud: ChatEndpoint | None = None
    if not args.no_cloud:
        key = os.environ.get(config.CLOUD_KEY_ENV)
        if key:
            cloud = ChatEndpoint(args.cloud_endpoint, model=args.cloud_model, api_key=key)

    try:
        run_chat(local, cloud, args.threshold, prompt=args.prompt)
    except httpx.ConnectError:
        hints = "\n".join(
            f"  http://localhost:{port}/v1  ({engines})"
            for port, engines in config.KNOWN_PORTS.items()
        )
        print(
            f"Could not connect to {args.endpoint}.\n"
            f"Start an engine first (see quickstarts/), then point --endpoint at it:\n{hints}",
            file=sys.stderr,
        )
        return 1
    finally:
        local.close()
        if cloud is not None:
            cloud.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
