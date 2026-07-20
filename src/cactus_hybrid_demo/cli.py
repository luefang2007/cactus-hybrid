"""Command-line entry point."""

from __future__ import annotations

import argparse
import platform
import sys

from rich.console import Console

from .chat import ChatSession
from .config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_THRESHOLD,
    MODEL_ID,
)
from .contracts import GenerationConfig
from .probe import default_probe_path
from .providers import OpenAICompatibleProvider, openrouter_provider
from .runtimes import RuntimeChoice, auto_candidates, create_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gemma 4 local/cloud handoff demo")
    parser.add_argument(
        "--runtime",
        choices=("auto", "cactus", "mlx", "transformers"),
        default="auto",
    )
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id")
    parser.add_argument("--model-path", help="local Cactus bundle")
    parser.add_argument("--mlx-model", help="MLX model id or converted directory")
    parser.add_argument("--probe", default=str(default_probe_path()))
    parser.add_argument("--bits", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--cactus-backend", choices=("cpu", "metal"))
    parser.add_argument("--quantization", choices=("auto", "int4", "none"), default="auto")
    parser.add_argument(
        "--threshold",
        type=_unit_float,
        default=DEFAULT_THRESHOLD,
        help="handoff below this local correctness confidence",
    )
    parser.add_argument("--max-tokens", type=_positive_int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-reasoning", action="store_true")
    parser.add_argument("--single-turn", action="store_true")

    parser.add_argument(
        "--provider", choices=("openrouter", "openai-compatible", "none"), default="openrouter"
    )
    parser.add_argument("--cloud-model", default=DEFAULT_OPENROUTER_MODEL)
    parser.add_argument("--cloud-base-url", help="base URL for an OpenAI-compatible provider")
    parser.add_argument("--cloud-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--no-key-prompt", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()
    runtime = _load_runtime(args, console)
    provider = _provider(args)
    try:
        ChatSession(
            runtime,
            provider,
            config=GenerationConfig(
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                reasoning=not args.no_reasoning,
            ),
            threshold=args.threshold,
            history=not args.single_turn,
            prompt_for_key=not args.no_key_prompt,
            console=console,
        ).run()
    finally:
        runtime.close()
    return 0


def _load_runtime(args, console: Console):
    if args.runtime == "auto":
        choices = auto_candidates()
    else:
        device = args.cactus_backend
        if (
            args.runtime == "cactus"
            and device is None
            and platform.system() == "Darwin"
            and platform.machine().lower() == "arm64"
        ):
            device = "metal"
        choices = [RuntimeChoice(args.runtime, device)]

    errors: list[str] = []
    for choice in choices:
        try:
            runtime = create_runtime(
                choice,
                model_id=args.model,
                model_path=args.model_path,
                mlx_model=args.mlx_model,
                probe_path=args.probe,
                bits=args.bits,
                quantization=args.quantization,
            )
            if errors:
                console.print(f"[yellow]Auto fallback:[/] {errors[-1]}")
            return runtime
        except Exception as exc:
            errors.append(f"{choice.runtime}: {exc}")
            if args.runtime != "auto":
                raise
    raise RuntimeError("No local runtime is available:\n  " + "\n  ".join(errors))


def _provider(args):
    if args.provider == "none":
        return None
    if args.provider == "openrouter":
        return openrouter_provider(args.cloud_model)
    if not args.cloud_base_url:
        raise SystemExit("--cloud-base-url is required for openai-compatible")
    return OpenAICompatibleProvider(
        name="OpenAI-compatible cloud",
        base_url=args.cloud_base_url,
        model=args.cloud_model,
        key_env=args.cloud_key_env,
    )


def _unit_float(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


if __name__ == "__main__":
    sys.exit(main())
