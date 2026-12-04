"""Unit tests for Step 2 causal self-attention and checkpoint round-trips."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from src.model import (
    AttentionLanguageModel,
    BigramLanguageModel,
    MultiHeadCausalAttention,
    load_checkpoint,
)
from src.tokenizer import CharTokenizer
from src.train import save_checkpoint


class TestCausalAttention(unittest.TestCase):
    def test_causal_mask_no_future_leakage(self) -> None:
        torch.manual_seed(0)
        model = AttentionLanguageModel(vocab_size=20, n_embd=16, n_head=4, block_size=12)
        model.eval()

        x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
        x2 = torch.tensor([[1, 2, 3, 17, 18, 19]])  # mutated tokens at index >= 3

        logits1, _ = model(x1)
        logits2, _ = model(x2)

        # Positions 0, 1, 2 must be completely unaffected by tokens at index >= 3.
        self.assertTrue(torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-6))

    def test_causal_mask_zero_future_gradient(self) -> None:
        torch.manual_seed(1)
        attn = MultiHeadCausalAttention(n_embd=16, n_head=4, block_size=10)
        x = torch.randn(1, 6, 16, requires_grad=True)

        out = attn(x)
        loss = out[:, 2, :].sum()  # only query position 2
        loss.backward()

        assert x.grad is not None
        # Future positions (3, 4, 5) must have strictly zero gradient.
        self.assertTrue(torch.equal(x.grad[:, 3:, :], torch.zeros_like(x.grad[:, 3:, :])))
        # Past/current positions (0, 1, 2) should receive non-zero gradient.
        self.assertGreater(x.grad[:, :3, :].abs().sum().item(), 0.0)

    def test_attention_weights_causal_and_normalized(self) -> None:
        torch.manual_seed(2)
        attn = MultiHeadCausalAttention(n_embd=16, n_head=4, block_size=10)
        attn.eval()
        x = torch.randn(2, 6, 16)

        _, weights = attn(x, return_weights=True)
        self.assertEqual(weights.shape, (2, 4, 6, 6))

        # Every query row must sum to 1.0.
        row_sums = weights.sum(dim=-1)
        self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))

        # All upper-triangular entries (j > i) must be strictly zero.
        upper = torch.triu(weights, diagonal=1)
        self.assertTrue(torch.equal(upper, torch.zeros_like(upper)))

    def test_long_prompt_cropping(self) -> None:
        torch.manual_seed(3)
        model = AttentionLanguageModel(vocab_size=25, n_embd=16, n_head=4, block_size=8)
        model.eval()

        long_idx = torch.randint(0, 25, (1, 15))
        probs = model.next_token_probs(long_idx, top_k=5)
        self.assertEqual(len(probs), 5)

        attn_info = model.attention_weights(long_idx)
        self.assertEqual(len(attn_info["token_ids"]), 8)
        self.assertEqual(len(attn_info["avg"]), 8)
        self.assertEqual(len(attn_info["heads"]), 4)

        generated = list(model.generate_stream(long_idx, max_new_tokens=10))
        self.assertEqual(len(generated), 10)

    def test_checkpoint_roundtrip(self) -> None:
        tok = CharTokenizer.from_text("abcdefg ")
        bigram = BigramLanguageModel(vocab_size=tok.vocab_size)
        attn = AttentionLanguageModel(vocab_size=tok.vocab_size, n_embd=16, n_head=4, block_size=12)
        sample = torch.tensor([[0, 1, 2, 3]])

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bigram_path = tmp / "bigram.pt"
            attn_path = tmp / "attention.pt"

            save_checkpoint(
                bigram_path,
                bigram,
                tok,
                model_type="bigram",
                config={"vocab_size": tok.vocab_size},
                step_name="Test Bigram",
                metrics={"val_loss": 2.5},
            )
            save_checkpoint(
                attn_path,
                attn,
                tok,
                model_type="attention",
                config={
                    "vocab_size": tok.vocab_size,
                    "n_embd": 16,
                    "n_head": 4,
                    "block_size": 12,
                    "dropout": 0.0,
                },
                step_name="Test Attention",
                metrics={"val_loss": 2.1},
            )

            b_loaded, b_tok, b_meta = load_checkpoint(bigram_path)
            a_loaded, a_tok, a_meta = load_checkpoint(attn_path)

            self.assertEqual(b_tok.chars, tok.chars)
            self.assertEqual(a_tok.chars, tok.chars)
            self.assertEqual(b_meta["model_type"], "bigram")
            self.assertEqual(a_meta["model_type"], "attention")

            bigram.eval()
            attn.eval()
            self.assertTrue(torch.allclose(bigram(sample)[0], b_loaded(sample)[0], atol=1e-6))
            self.assertTrue(torch.allclose(attn(sample)[0], a_loaded(sample)[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
