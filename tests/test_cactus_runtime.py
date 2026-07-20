from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from cactus_hybrid_demo.config import MODEL_ID
from cactus_hybrid_demo.contracts import GenerationConfig
from cactus_hybrid_demo.runtimes.cactus import CactusRuntime


def fake_cactus() -> ModuleType:
    module = ModuleType("cactus")
    module.cactus_set_backend = lambda _backend: 0
    module.get_bundle_dir = lambda _model, bits=4: Path("unused")
    module.ensure_model = lambda _model: Path("unused")
    module.cactus_init = lambda _bundle: 1
    module.cactus_destroy = lambda _handle: None

    def complete(_handle, _messages, options=None, callback=None):
        module.options = options
        module.callback = callback
        return {"response": "answer", "thinking": "plan", "confidence": 0.75}

    module.cactus_complete = complete
    return module


class CactusRuntimeTests(unittest.TestCase):
    def test_uses_buffered_native_probe_scoring(self) -> None:
        module = fake_cactus()
        with (
            TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"cactus": module}),
        ):
            runtime = CactusRuntime(MODEL_ID, model_path=directory)
            chunks = []
            result = runtime.generate(
                [{"role": "user", "content": "hello"}],
                GenerationConfig(),
                lambda channel, text: chunks.append((channel, text)),
            )

        self.assertEqual(chunks, [("thinking", "plan"), ("answer", "answer")])
        self.assertEqual(result.confidence, 0.75)
        self.assertTrue(module.options["auto_handoff"])
        self.assertEqual(module.options["confidence_threshold"], 0.0)
        self.assertIsNone(module.callback)


if __name__ == "__main__":
    unittest.main()
