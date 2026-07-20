"""Routing policy, intentionally independent of inference runtimes."""


def should_handoff(confidence: float, threshold: float) -> bool:
    """Return True when local correctness confidence is below the threshold."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return confidence < threshold
