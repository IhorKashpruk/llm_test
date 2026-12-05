"""Unit tests for Step 9 multi-turn context management and truncation."""

from __future__ import annotations

import unittest

from src.chat_format import DEFAULT_SYSTEM_PROMPT, build_chat_prompt_ids
from src.tokenizer import BPETokenizer


class TestChatApp(unittest.TestCase):
    def setUp(self) -> None:
        corpus = (
            "You are a helpful assistant. Hello! Hi there! What color is the sky? "
            "The sky is blue on a clear sunny day. Tell me a short story about a cat. "
            "A little cat found a warm sunbeam and fell fast asleep."
        )
        self.tok = BPETokenizer.train(corpus, vocab_size=300)

    def test_build_chat_prompt_ids_keeps_recent_turns_within_block_size(self) -> None:
        messages = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there! How can I help you today?"},
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "The sky is blue on a clear sunny day."},
            {"role": "user", "content": "Tell me about a cat."},
        ]
        prompt_ids, stats = build_chat_prompt_ids(
            messages, DEFAULT_SYSTEM_PROMPT, self.tok, block_size=64
        )
        self.assertLessEqual(len(prompt_ids), 64)
        self.assertEqual(prompt_ids[-1], self.tok.special_tokens["<|assistant|>"])
        self.assertEqual(stats["prompt_tokens"], len(prompt_ids))
        self.assertEqual(stats["turns_kept"] + stats["turns_dropped"], len(messages))
        self.assertGreaterEqual(stats["turns_dropped"], 1)

        decoded = self.tok.decode(prompt_ids)
        self.assertIn("Tell me about a cat.", decoded)
        self.assertTrue(decoded.startswith("<|system|>"))

    def test_build_chat_prompt_ids_truncates_oversized_single_turn(self) -> None:
        long_prompt = "Hello! " * 40
        prompt_ids, stats = build_chat_prompt_ids(
            [{"role": "user", "content": long_prompt}],
            DEFAULT_SYSTEM_PROMPT,
            self.tok,
            block_size=32,
        )
        self.assertEqual(len(prompt_ids), 32)
        self.assertEqual(prompt_ids[-1], self.tok.special_tokens["<|assistant|>"])
        self.assertEqual(stats["turns_kept"], 1)
        self.assertEqual(stats["turns_dropped"], 0)

    def test_build_chat_prompt_ids_custom_system_prompt(self) -> None:
        prompt_ids, stats = build_chat_prompt_ids(
            [{"role": "user", "content": "Hi!"}],
            "Speak like a pirate.",
            self.tok,
            block_size=64,
        )
        decoded = self.tok.decode(prompt_ids)
        self.assertTrue(decoded.startswith("<|system|>Speak like a pirate.<|user|>Hi!<|assistant|>"))
        self.assertEqual(stats["turns_kept"], 1)


if __name__ == "__main__":
    unittest.main()
