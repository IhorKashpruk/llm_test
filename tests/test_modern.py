"""Unit tests for Step 5 ModernLLM (RMSNorm, RoPE, SwiGLU, and KV Caching)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from src.model import (
    ModernLLM,
    RMSNorm,
    apply_rope,
    load_checkpoint,
    precompute_rope_freqs,
)
from src.tokenizer import BPETokenizer
from src.train import save_checkpoint


class TestModernLLM(unittest.TestCase):
    def test_rmsnorm_unit_rms(self) -> None:
        norm = RMSNorm(dim=16, eps=1e-6)
        x = torch.randn(2, 5, 16) * 5.0 + 3.0
        y = norm(x)
        rms = y.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-4))

    def test_rope_relative_position_invariance(self) -> None:
        head_size = 8
        cos, sin = precompute_rope_freqs(head_size=head_size, max_seq_len=32)
        q = torch.randn(1, 2, 1, head_size)
        k = torch.randn(1, 2, 1, head_size)

        # Dot product between q at pos 5 and k at pos 2 should match q at pos 15 and k at pos 12.
        q_5 = apply_rope(q, cos[5:6], sin[5:6])
        k_2 = apply_rope(k, cos[2:3], sin[2:3])
        dot_a = (q_5 * k_2).sum(dim=-1)

        q_15 = apply_rope(q, cos[15:16], sin[15:16])
        k_12 = apply_rope(k, cos[12:13], sin[12:13])
        dot_b = (q_15 * k_12).sum(dim=-1)

        self.assertTrue(torch.allclose(dot_a, dot_b, atol=1e-5))

    def test_modern_causal_mask_no_future_leakage(self) -> None:
        torch.manual_seed(0)
        model = ModernLLM(vocab_size=32, n_embd=16, n_head=4, n_layer=3, block_size=16, dropout=0.1)
        model.eval()

        x1 = torch.tensor([[1, 2, 3, 4, 5, 6]])
        x2 = torch.tensor([[1, 2, 3, 21, 22, 23]])
        logits1, _ = model(x1)
        logits2, _ = model(x2)
        self.assertTrue(torch.allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-5))

    def test_kv_cache_matches_uncached_exact(self) -> None:
        torch.manual_seed(42)
        model = ModernLLM(vocab_size=32, n_embd=16, n_head=4, n_layer=3, block_size=12, dropout=0.0)
        model.eval()

        prompt = torch.tensor([[2, 5, 7, 1]])
        # Compare step-by-step cached decode logits against full uncached forward within block_size.
        logits_prefill, _, past_kvs = model(prompt, use_cache=True, pos_offset=0)
        logits_full, _ = model(prompt)
        self.assertTrue(torch.allclose(logits_prefill, logits_full, atol=1e-5))

        seq = prompt.clone()
        pos = prompt.size(1)
        for next_tok in [9, 4, 11, 3, 8]:
            tok_tensor = torch.tensor([[next_tok]])
            seq = torch.cat([seq, tok_tensor], dim=1)
            logits_step, _, past_kvs = model(
                tok_tensor, past_kvs=past_kvs, use_cache=True, pos_offset=pos
            )
            pos += 1
            logits_uncached, _ = model(seq)
            self.assertTrue(
                torch.allclose(logits_step[:, -1, :], logits_uncached[:, -1, :], atol=1e-5)
            )

        # Verify seeded generation yields identical tokens with and without KV cache (within block_size).
        torch.manual_seed(123)
        out_cached = model.generate(prompt, max_new_tokens=6, temperature=0.9, top_k=10, use_cache=True)
        torch.manual_seed(123)
        out_uncached = model.generate(prompt, max_new_tokens=6, temperature=0.9, top_k=10, use_cache=False)
        self.assertTrue(torch.equal(out_cached, out_uncached))

        # Verify sliding KV cache works cleanly well past block_size=12.
        long_out = model.generate(prompt, max_new_tokens=20, use_cache=True)
        self.assertEqual(long_out.shape, (1, 24))

    def test_modern_checkpoint_roundtrip(self) -> None:
        tok = BPETokenizer.train("the quick brown fox jumps over the lazy dog " * 6, vocab_size=280)
        model = ModernLLM(
            vocab_size=tok.vocab_size,
            n_embd=16,
            n_head=4,
            n_layer=2,
            block_size=16,
            dropout=0.0,
        )
        sample = torch.tensor([tok.encode("the quick fox")])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "modern.pt"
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
                    "block_size": 16,
                    "dropout": 0.0,
                    "rope_base": 10000.0,
                },
                step_name="Test Modern LLM",
                metrics={"val_loss": 3.0},
            )
            loaded, loaded_tok, meta = load_checkpoint(ckpt)
            self.assertEqual(meta["model_type"], "modern")
            self.assertEqual(meta["tokenizer_type"], "bpe")
            self.assertEqual(loaded_tok.decode(loaded_tok.encode("the fox")), "the fox")
            model.eval()
            self.assertTrue(torch.allclose(model(sample)[0], loaded(sample)[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
