"""Unit tests for Step 4 byte-level BPE tokenizer and checkpoint serialization."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from src.model import MiniGPT, load_checkpoint
from src.tokenizer import BPETokenizer, DEFAULT_SPECIAL_TOKENS, load_tokenizer
from src.train import save_checkpoint


class TestBPETokenizer(unittest.TestCase):
    def test_bpe_lossless_roundtrip_ascii_and_unicode(self) -> None:
        corpus = (
            "ROMEO: But soft! What light through yonder window breaks?\n"
            "JULIET: O Romeo, Romeo! Wherefore art thou Romeo?\n"
        ) * 10
        tok = BPETokenizer.train(corpus, vocab_size=300)

        samples = [
            "",
            "ROMEO: Hello world! 12345",
            "Привіт, світ! 🚀✨",
            "Multi\nline\twhitespace   check!",
        ]
        for text in samples:
            ids = tok.encode(text)
            self.assertEqual(tok.decode(ids), text)

    def test_bpe_special_tokens(self) -> None:
        tok = BPETokenizer.train("hello hello world", vocab_size=270)
        prompt = "<|system|>Be concise.<|user|>Hi!<|assistant|>Hello!<|eos|>"
        ids = tok.encode(prompt)

        for special in DEFAULT_SPECIAL_TOKENS:
            self.assertIn(tok.special_tokens[special], ids)
        self.assertEqual(tok.decode(ids), prompt)

        # allow_special=False should encode the tags as ordinary byte tokens instead of special IDs
        plain_ids = tok.encode("<|user|>", allow_special=False)
        self.assertNotIn(tok.special_tokens["<|user|>"], plain_ids)
        self.assertEqual(tok.decode(plain_ids), "<|user|>")

    def test_bpe_compression_ratio(self) -> None:
        corpus = (
            "First Citizen: Before we proceed any further, hear me speak.\n"
            "All: Speak, speak.\n"
            "First Citizen: You are all resolved rather to die than to famish?\n"
        ) * 20
        tok = BPETokenizer.train(corpus, vocab_size=350)
        ids = tok.encode(corpus)
        self.assertLess(len(ids), len(corpus))
        self.assertEqual(tok.decode(ids), corpus)

    def test_bpe_checkpoint_roundtrip(self) -> None:
        tok = BPETokenizer.train("the quick brown fox jumps over the lazy dog " * 5, vocab_size=280)
        restored_tok = load_tokenizer(tok.state_dict())
        self.assertIsInstance(restored_tok, BPETokenizer)
        self.assertEqual(restored_tok.encode("the quick fox"), tok.encode("the quick fox"))

        model = MiniGPT(vocab_size=tok.vocab_size, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0)
        sample = torch.tensor([tok.encode("the quick")])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "bpe_gpt.pt"
            save_checkpoint(
                ckpt,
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
                step_name="Test BPE MiniGPT",
                metrics={"val_loss": 3.5},
            )
            loaded, loaded_tok, meta = load_checkpoint(ckpt)
            self.assertEqual(meta["tokenizer_type"], "bpe")
            self.assertEqual(loaded_tok.decode(loaded_tok.encode("the fox 🚀")), "the fox 🚀")
            model.eval()
            self.assertTrue(torch.allclose(model(sample)[0], loaded(sample)[0], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
