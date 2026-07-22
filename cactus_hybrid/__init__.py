"""Demo client for Cactus-Compute/gemma-4-e2b-it-hybrid."""

from .confidence import TrailerStripper, extract_structured, format_trailer, split_trailer
from .routing import should_handoff

__version__ = "0.2.0"

__all__ = [
    "TrailerStripper",
    "extract_structured",
    "format_trailer",
    "should_handoff",
    "split_trailer",
]
