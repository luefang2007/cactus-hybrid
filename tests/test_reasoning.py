from __future__ import annotations

import unittest

from cactus_hybrid_demo.reasoning import ThinkingStreamParser, one_line, split_thinking


class ReasoningTests(unittest.TestCase):
    def test_split_thinking(self) -> None:
        thinking, answer = split_thinking("<think>work it out</think>\nThe answer.")
        self.assertEqual(thinking, "work it out")
        self.assertEqual(answer, "The answer.")

    def test_stream_parser_handles_split_tags(self) -> None:
        parser = ThinkingStreamParser()
        events = []
        for chunk in ["<thi", "nk>abc</th", "ink>xyz"]:
            events.extend(parser.feed(chunk))
        events.extend(parser.finish())
        self.assertEqual(events, [("thinking", "abc"), ("answer", "xyz")])

    def test_one_line(self) -> None:
        self.assertEqual(one_line("a\n b", limit=20), "a b")
        self.assertEqual(one_line("abcdefgh", limit=5), "abcd…")


if __name__ == "__main__":
    unittest.main()
