from __future__ import annotations

import unittest
from io import StringIO
from unittest.mock import patch

from rich.console import Console

from cactus_hybrid_demo.chat import ChatSession
from cactus_hybrid_demo.contracts import (
    GenerationConfig,
    LocalResult,
    Message,
    RuntimeCapabilities,
)


class FakeRuntime:
    name = "fake"
    description = "Fake local runtime"
    capabilities = RuntimeCapabilities(live_local_stream=True, native_probe=False)

    def __init__(self) -> None:
        self.requests: list[list[Message]] = []

    def generate(self, messages, config, on_token):
        self.requests.append(messages)
        on_token("thinking", "local reasoning")
        on_token("answer", "wrong local draft")
        return LocalResult("wrong local draft", "local reasoning", 0.2)

    def close(self) -> None:
        pass


class FakeProvider:
    name = "Fake cloud"

    def __init__(self, has_key: bool = True) -> None:
        self.requests: list[list[Message]] = []
        self.key = "key" if has_key else ""

    def has_key(self) -> bool:
        return bool(self.key)

    def set_key(self, key: str) -> None:
        self.key = key

    def stream(self, messages):
        self.requests.append(messages)
        yield "cloud answer"


class ChatSessionTests(unittest.TestCase):
    def make_session(self, provider: FakeProvider) -> ChatSession:
        return ChatSession(
            FakeRuntime(),
            provider,
            config=GenerationConfig(),
            threshold=0.85,
            history=True,
            prompt_for_key=True,
            console=Console(file=StringIO(), force_terminal=False),
        )

    def test_empty_key_is_prompted_once_before_chat(self) -> None:
        session = self.make_session(FakeProvider(has_key=False))
        with patch("cactus_hybrid_demo.chat.getpass.getpass", return_value="") as prompt:
            session._prompt_for_key_once()
            session._prompt_for_key_once()
        prompt.assert_called_once()

    def test_turn_never_intercepts_follow_up_as_api_key(self) -> None:
        session = self.make_session(FakeProvider(has_key=False))
        with patch(
            "cactus_hybrid_demo.chat.getpass.getpass",
            side_effect=AssertionError("turn prompted for a key"),
        ):
            session._turn("first question")

    def test_cloud_receives_original_history_not_local_draft(self) -> None:
        runtime = FakeRuntime()
        provider = FakeProvider()
        session = ChatSession(
            runtime,
            provider,
            config=GenerationConfig(),
            threshold=0.85,
            history=True,
            prompt_for_key=False,
            console=Console(file=StringIO(), force_terminal=False),
        )

        session._turn("first question")
        session._turn("follow-up")

        self.assertEqual(
            provider.requests[1],
            [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "cloud answer"},
                {"role": "user", "content": "follow-up"},
            ],
        )
        self.assertNotIn("wrong local draft", str(provider.requests[1]))


if __name__ == "__main__":
    unittest.main()
