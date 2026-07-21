"""Demo client and conformance tools for Cactus-Compute/gemma-4-e2b-it-hybrid."""

from .confidence import TrailerStripper, extract_structured, format_trailer, split_trailer
from .probe import HandoffProbe, default_probe_path
from .routing import should_handoff

__version__ = "0.2.0"

__all__ = [
    "HandoffProbe",
    "TrailerStripper",
    "default_probe_path",
    "extract_structured",
    "format_trailer",
    "should_handoff",
    "split_trailer",
]
