"""Unit tests for Step 7 chat formatting, assistant-only loss masking, and SFT dataset."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from src.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    encode_sft_example,
    format_conversation,
)
from src.model import ModernLLM, load_checkpoint
from src.sft_data import ensure_sft_dataset
from src.tokenizer import BPETokenizer
from src.train import save_checkpoint


class TestSFT(unittest.TestCase):
    def test_format_conversation_roles_and_generation_prompt(self) -> None:
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi!"},
            {"role": "assistant", "content": "Hello!"},
        ]
        formatted = format_conversation(msgs, add_generation_prompt=False)
        self.assertEqual(
            formatted,
            "<|system|>Be brief.<|user|>Hi!<|assistant|>Hello!<|eos|>",
        )

        prompt_only = format_conversation(msgs[:2], add_generation_prompt=True)
        self.assertEqual(
            prompt_only,
            "<|system|>Be brief.<|user|>Hi!<|assistant|>",
        )

    def test_sft_loss_masking_ignores_system_and_user_tokens(self) -> None:
        tok = BPETokenizer.train(
            "You are a helpful assistant. Hello! Hi there! How can I help you?",
            vocab_size=280,
        )
        msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        x, y = encode_sft_example(msgs, tok, block_size=64)
        self.assertEqual(len(x), 64)
        self.assertEqual(len(y), 64)

        # Prefix tokens predicting system, user, and <|assistant|> header must be masked (-100).
        assistant_header = tok.special_tokens["<|assistant|>"]
        header_pos = x.index(assistant_header)
        self.assertTrue(all(target == IGNORE_INDEX for target in y[:header_pos]))

        # The target right at header_pos predicts the first assistant token and must NOT be masked.
        eos_id = tok.special_tokens["<|eos|>"]
        reply_ids = tok.encode("Hi there!", allow_special=False) + [eos_id]
        unmasked = [target for target in y[header_pos:] if target != IGNORE_INDEX]
        self.assertEqual(unmasked, reply_ids)

    def test_sft_dataset_generation_and_loading(self) -> None:
        tok = BPETokenizer.train(
            "You are a helpful assistant. Hello! What color is the sky? Blue.",
            vocab_size=300,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "sft_chat.jsonl"
            conversations = ensure_sft_dataset(jsonl_path)
            self.assertGreaterEqual(len(conversations), 150)

            # Verify every generated conversation keeps at least one unmasked target within block_size=64.
            for msgs in conversations:
                _, y = encode_sft_example(msgs, tok, block_size=64)
                self.assertTrue(any(target != IGNORE_INDEX for target in y), msgs)

    def test_sft_checkpoint_preserves_tokenizer_and_chat_mode(self) -> None:
        tok = BPETokenizer.train("Hello world! You are a helpful assistant.", vocab_size=280)
        model = ModernLLM(
            vocab_size=tok.vocab_size, n_embd=16, n_head=4, n_layer=2, block_size=32, dropout=0.0
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "sft.pt"
            save_checkpoint(
                ckpt,
                model,
                tok,
                model_type="modern",
                config={
                    "vocab_size": tok.vocab_size,
                    "n_embd": 16,
                    "n_head": 4,
                    "n_layer": 2,
                    "block_size": 32,
                    "dropout": 0.0,
                    "rope_base": 10000.0,
                },
                step_name="Step 7: SFT Assistant",
                metrics={"stage": "sft", "chat_mode": True, "val_loss": 1.5},
            )
            _, loaded_tok, meta = load_checkpoint(ckpt)
            self.assertEqual(meta["tokenizer_type"], "bpe")
            self.assertTrue(meta["metrics"]["chat_mode"])
            self.assertIn("<|assistant|>", loaded_tok.special_tokens)


if __name__ == "__main__":
    unittest.main()
