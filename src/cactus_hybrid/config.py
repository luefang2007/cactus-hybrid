"""Shared defaults for the demo client and conformance tools."""

MODEL_REPO = "Cactus-Compute/gemma-4-e2b-it-hybrid"
PROBE_LAYER = 28
PROBE_FEAT = 1536
PROBE_MAX_TOKENS = 1024
DEFAULT_THRESHOLD = 0.85

DEFAULT_LOCAL_ENDPOINT = "http://localhost:8080/v1"
DEFAULT_CLOUD_ENDPOINT = "https://openrouter.ai/api/v1"
DEFAULT_CLOUD_MODEL = "moonshotai/kimi-k2.5"
CLOUD_KEY_ENV = "OPENROUTER_API_KEY"

# Common local serve ports, used only for a helpful connection-error message.
KNOWN_PORTS = {
    8080: "llama-server / mlx_lm.server",
    8000: "vllm serve / transformers serve",
    11434: "ollama serve",
}
