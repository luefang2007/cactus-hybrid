from __future__ import annotations

import unittest
from unittest.mock import patch

from cactus_hybrid_demo.runtimes import RuntimeChoice, auto_candidates


class RuntimeSelectionTests(unittest.TestCase):
    @patch("platform.machine", return_value="arm64")
    @patch("platform.system", return_value="Darwin")
    def test_apple_silicon_prefers_cactus_metal(self, _system, _machine) -> None:
        self.assertEqual(
            auto_candidates(),
            [
                RuntimeChoice("cactus", "metal"),
                RuntimeChoice("mlx"),
                RuntimeChoice("transformers"),
            ],
        )

    @patch("platform.machine", return_value="aarch64")
    @patch("platform.system", return_value="Linux")
    def test_linux_arm_prefers_cactus(self, _system, _machine) -> None:
        self.assertEqual(
            auto_candidates(),
            [RuntimeChoice("cactus"), RuntimeChoice("transformers")],
        )

    @patch("platform.machine", return_value="x86_64")
    @patch("platform.system", return_value="Linux")
    def test_x86_uses_transformers(self, _system, _machine) -> None:
        self.assertEqual(auto_candidates(), [RuntimeChoice("transformers")])


if __name__ == "__main__":
    unittest.main()
