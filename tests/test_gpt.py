"""Unit tests for Step 3 MiniGPT, Top-K/Top-P filtering, and cosine LR scheduling."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from src.model import MiniGPT, filter_logits, load_checkpoint
from src.tokenizer import CharTokenizer
from src.train import get_lr, save_checkpoint


class TestMiniGPT(unittest.TestCase):
    def test_minigpt_causal_mask_no_future_leakage(self) -> None:
        torch.manual_seed(0)
        model = MiniGPT(vocab_size=24, n_embd=16, n_head=4, n_layer=3, block_size=12, dropout=0.1)
        model.eval()

        x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
        x2 = torch.tensor([[1, 2, 3, 19, 20, 21]])

        logits1, _ = model(x1)
        logits2, _ = model(x2)
        self.assertTrue(torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5))

    def test_minigpt_forward_loss_and_attention_weights(self) -> None:
        torch.manual_seed(1)
        model = MiniGPT(vocab_size=24, n_embd=16, n_head=4, n_layer=3, block_size=12, dropout=0.0)
        model.eval()

        x = torch.tensor([[1, 2, 3, 4, 5]])
        y = torch.tensor([[2, 3, 4, 5, 6]])
        logits, loss = model(x, y)

        self.assertEqual(logits.shape, (1, 5, 24))
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())

        attn = model.attention_weights(x)
        self.assertEqual(attn["layer"], 2)
        self.assertEqual(attn["n_layer"], 3)
        self.assertEqual(len(attn["token_ids"]), 5)
        self.assertEqual(len(attn["avg"]), 5)
        self.assertEqual(len(attn["heads"]), 4)

    def test_top_k_and_top_p_filtering(self) -> None:
        logits = torch.tensor([[5.0, 4.0, 1.0, -2.0, -5.0]])

        k_filtered = filter_logits(logits, top_k=2)
        self.assertEqual(torch.isfinite(k_filtered).sum().item(), 2)
        self.assertTrue(torch.isfinite(k_filtered[0, 0]).item())
        self.assertTrue(torch.isfinite(k_filtered[0, 1]).item())

        p_filtered = filter_logits(logits, top_p=0.8)
        finite_count = torch.isfinite(p_filtered).sum().item()
        self.assertGreaterEqual(finite_count, 1)
        self.assertLess(finite_count, 5)

        torch.manual_seed(2)
        model = MiniGPT(vocab_size=20, n_embd=16, n_head=4, n_layer=2, block_size=8, dropout=0.0)
        model.eval()
        idx = torch.tensor([[0, 1, 2]])
        probs = model.next_token_probs(idx, top_k=5, sample_top_k=3, sample_top_p=0.9)
        self.assertEqual(len(probs), 5)
        tokens = list(model.generate_stream(idx, max_new_tokens=6, top_k=3, top_p=0.9))
        self.assertEqual(len(tokens), 6)

    def test_lr_schedule_warmup_and_cosine_decay(self) -> None:
        max_lr = 1e-2
        min_lr = 1e-3
        warmup = 100
        max_steps = 1000

        lr_start = get_lr(0, max_steps, max_lr, min_lr, warmup)
        lr_mid_warmup = get_lr(49, max_steps, max_lr, min_lr, warmup)
        lr_peak = get_lr(warmup, max_steps, max_lr, min_lr, warmup)
        lr_end = get_lr(max_steps, max_steps, max_lr, min_lr, warmup)

        self.assertAlmostEqual(lr_start, max_lr / warmup, places=7)
        self.assertGreater(lr_mid_warmup, lr_start)
        self.assertAlmostEqual(lr_peak, max_lr, places=7)
        self.assertAlmostEqual(lr_end, min_lr, places=7)

    def test_minigpt_checkpoint_roundtrip(self) -> None:
        tok = CharTokenizer.from_text("hello shakespeare!")
        model = MiniGPT(vocab_size=tok.vocab_size, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0)
        sample = torch.tensor([[0, 1, 2, 3]])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "gpt.pt"
            save_checkpoint(
                ckpt_path,
                model,
                tok,
                model_type="gpt",
                config={
                    "vocab_size": tok.vocab_size,
                    "n_embd": 16,
                    "n_head": 4,
                    "n_layer": 2,
                    "block_size": 12,
                    "dropout": 0.0,
                },
                step_name="Test MiniGPT",
                metrics={"val_loss": 1.8},
            )
            loaded, loaded_tok, meta = load_checkpoint(ckpt_path)
            self.assertEqual(loaded_tok.chars, tok.chars)
            self.assertEqual(meta["model_type"], "gpt")
            model.eval()
            self.assertTrue(torch.allclose(model(sample)[0], loaded(sample)[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
