"""Local-first hybrid inference demo."""

from .contracts import GenerationConfig, LocalResult, Message, RuntimeCapabilities
from .routing import should_handoff

__all__ = [
    "GenerationConfig",
    "LocalResult",
    "Message",
    "RuntimeCapabilities",
    "should_handoff",
]

__version__ = "0.1.0"
