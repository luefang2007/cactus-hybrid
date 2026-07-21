"""gemma-4-e2b-it-hybrid-vllm: vLLM plugin for Cactus-Compute/gemma-4-e2b-it-hybrid.

Registered via the ``vllm.general_plugins`` setuptools entry point, so a
plain ``pip install gemma-4-e2b-it-hybrid-vllm`` makes stock
``vllm serve Cactus-Compute/gemma-4-e2b-it-hybrid`` work.
"""

__version__ = "0.1.0"


def register() -> None:
    """vllm.general_plugins entry point.

    Runs in every vLLM process (API server, engine core, workers) and may
    run more than once per process — it must stay re-entrant and must not
    initialize CUDA, hence the lazy ``module:Class`` string registration.
    """
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "Gemma4E2BItHybridForCausalLM",
        "gemma_4_e2b_it_hybrid_vllm.model:Gemma4E2BItHybridForCausalLM",
    )
