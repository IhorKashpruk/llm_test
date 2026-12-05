"""Unit tests for Step 6 pre-training utilities (gradient accumulation, perplexity, EOS stopping)."""

from __future__ import annotations

import math
import unittest

import torch

from src.model import ModernLLM
from src.tokenizer import BPETokenizer
from src.train import compute_perplexity, get_autocast_context, normalize_tinystories


class TestPretraining(unittest.TestCase):
    def test_gradient_accumulation_matches_large_batch(self) -> None:
        torch.manual_seed(0)
        model_full = ModernLLM(
            vocab_size=32, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0
        )
        model_accum = ModernLLM(
            vocab_size=32, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0
        )
        model_accum.load_state_dict(model_full.state_dict())

        x = torch.randint(0, 32, (8, 10))
        y = torch.randint(0, 32, (8, 10))

        # Single batch of 8
        model_full.zero_grad()
        _, loss_full = model_full(x, y)
        loss_full.backward()

        # Two accumulated micro-batches of 4
        model_accum.zero_grad()
        for start in (0, 4):
            _, loss_micro = model_accum(x[start : start + 4], y[start : start + 4])
            (loss_micro / 2.0).backward()

        for p1, p2 in zip(model_full.parameters(), model_accum.parameters()):
            assert p1.grad is not None and p2.grad is not None
            self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-5))

    def test_perplexity_and_autocast_context(self) -> None:
        self.assertAlmostEqual(compute_perplexity(math.log(10.0)), 10.0, places=5)
        ctx, resolved, use_scaler = get_autocast_context("cpu", "auto")
        self.assertEqual(resolved, "fp32")
        self.assertFalse(use_scaler)
        with ctx:
            self.assertEqual(1 + 1, 2)

    def test_tinystories_eos_normalization(self) -> None:
        raw = "Once upon a time.<|endoftext|>Next story.<|endoftext|>"
        norm = normalize_tinystories(raw)
        self.assertNotIn("<|endoftext|>", norm)
        self.assertIn("<|eos|>", norm)

        tok = BPETokenizer.train(norm, vocab_size=280)
        ids = tok.encode(norm, allow_special=True)
        eos_id = tok.special_tokens["<|eos|>"]
        self.assertEqual(ids.count(eos_id), 2)
        self.assertEqual(tok.decode(ids), norm)

    def test_generate_stream_stops_on_eos(self) -> None:
        torch.manual_seed(42)
        model = ModernLLM(
            vocab_size=16, n_embd=16, n_head=4, n_layer=2, block_size=8, dropout=0.0
        )
        # Force lm_head bias/weights so token 5 is overwhelmingly likely
        with torch.no_grad():
            model.lm_head.weight.zero_()
            model.lm_head.weight[5, :] = 10.0
        model.eval()

        prompt = torch.tensor([[1, 2, 3]])
        tokens = list(model.generate_stream(prompt, max_new_tokens=10, eos_token_id=5))
        self.assertEqual(tokens, [])


if __name__ == "__main__":
    unittest.main()
