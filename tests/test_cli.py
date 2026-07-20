from __future__ import annotations

import unittest
from contextlib import redirect_stderr
from io import StringIO

from cactus_hybrid_demo.cli import build_parser


class CLITests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.runtime, "auto")
        self.assertEqual(args.threshold, 0.85)
        self.assertEqual(args.max_tokens, 4096)
        self.assertFalse(args.no_reasoning)
        self.assertFalse(args.single_turn)

    def test_threshold_is_bounded(self) -> None:
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["--threshold", "1.1"])


if __name__ == "__main__":
    unittest.main()
