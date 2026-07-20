from __future__ import annotations

import unittest

from cactus_hybrid_demo.routing import should_handoff


class RoutingTests(unittest.TestCase):
    def test_handoff_direction(self) -> None:
        self.assertTrue(should_handoff(0.40, 0.85))
        self.assertFalse(should_handoff(0.85, 0.85))
        self.assertFalse(should_handoff(0.95, 0.85))

    def test_ranges(self) -> None:
        with self.assertRaises(ValueError):
            should_handoff(-0.1, 0.5)
        with self.assertRaises(ValueError):
            should_handoff(0.5, 1.1)


if __name__ == "__main__":
    unittest.main()
