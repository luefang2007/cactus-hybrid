from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cactus_hybrid_demo.probe import HandoffProbe, default_probe_path, ensure_native_probe


class ProbeTests(unittest.TestCase):
    def test_installs_native_probe_into_cactus_bundle(self) -> None:
        with TemporaryDirectory() as directory:
            target = ensure_native_probe(directory)
            self.assertEqual(target, Path(directory) / "handoff_probe.bin")
            self.assertEqual(target.read_bytes()[:8], b"CHP10P6\0")
            self.assertTrue((Path(directory) / "handoff_probe.json").exists())

    def test_released_checkpoint_shape_and_score(self) -> None:
        probe = HandoffProbe(default_probe_path())
        hidden = np.random.default_rng(7).normal(size=(13, 1536)).astype(np.float32)

        self.assertEqual(probe.feature_size, 1536)
        self.assertAlmostEqual(probe.p_wrong(hidden), 0.5345231833, places=7)

    def test_rejects_wrong_shape(self) -> None:
        probe = HandoffProbe(default_probe_path())
        with self.assertRaisesRegex(ValueError, "expected hidden states"):
            probe.p_wrong(np.zeros((2, 8), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
