"""Unit tests for Step 8 DPO loss, sequence log-probabilities, and preference data."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from src.chat_format import DEFAULT_SYSTEM_PROMPT, IGNORE_INDEX, encode_sft_example
from src.dpo import dpo_loss, sequence_logprobs, sequence_logprobs_and_nll
from src.dpo_data import ensure_dpo_dataset
from src.model import ModernLLM
from src.tokenizer import BPETokenizer


class TestDPO(unittest.TestCase):
    def test_sequence_logprobs_respects_ignore_index(self) -> None:
        torch.manual_seed(0)
        model = ModernLLM(
            vocab_size=32, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0
        )
        model.eval()

        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        y_all = torch.tensor([[2, 3, 4, 5, 6, 7]])
        y_masked = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 4, 5, IGNORE_INDEX, IGNORE_INDEX]])

        lp_all = sequence_logprobs(model, x, y_all)
        lp_masked = sequence_logprobs(model, x, y_masked)

        self.assertEqual(lp_all.shape, (1,))
        self.assertLess(lp_all.item(), 0.0)
        # Masked sequence sums fewer negative log-probs, so its value is strictly closer to 0.
        self.assertGreater(lp_masked.item(), lp_all.item())

    def test_sequence_logprobs_and_nll_matches_cross_entropy(self) -> None:
        torch.manual_seed(1)
        model = ModernLLM(
            vocab_size=32, n_embd=16, n_head=4, n_layer=2, block_size=12, dropout=0.0
        )
        model.eval()
        x = torch.tensor([[1, 2, 3, 4, 5, 6]])
        y = torch.tensor([[IGNORE_INDEX, IGNORE_INDEX, 4, 5, 6, IGNORE_INDEX]])

        seq_lp, mean_nll = sequence_logprobs_and_nll(model, x, y)
        logits, _ = model(x)
        ce = F.cross_entropy(logits.view(-1, 32), y.view(-1), ignore_index=IGNORE_INDEX)
        self.assertAlmostEqual(mean_nll.item(), ce.item(), places=5)
        self.assertAlmostEqual(-seq_lp.item() / 3.0, ce.item(), places=5)

    def test_dpo_loss_zero_margin_equals_ln2(self) -> None:
        lp = torch.tensor([-5.0, -3.2, -4.1])
        loss, stats = dpo_loss(lp, lp - 1.0, lp, lp - 1.0, beta=0.1)
        self.assertAlmostEqual(loss.item(), math.log(2.0), places=5)
        self.assertAlmostEqual(stats["reward_margin"], 0.0, places=5)

    def test_dpo_loss_decreases_when_chosen_preferred(self) -> None:
        ref_c = torch.tensor([-5.0, -4.0])
        ref_r = torch.tensor([-5.0, -4.0])

        # Policy increases chosen relative to reference and decreases rejected.
        good_c = torch.tensor([-3.0, -2.0])
        good_r = torch.tensor([-7.0, -6.0])
        loss_good, stats_good = dpo_loss(good_c, good_r, ref_c, ref_r, beta=0.1)

        # Policy prefers rejected instead.
        bad_c = torch.tensor([-7.0, -6.0])
        bad_r = torch.tensor([-3.0, -2.0])
        loss_bad, stats_bad = dpo_loss(bad_c, bad_r, ref_c, ref_r, beta=0.1)

        self.assertLess(loss_good.item(), math.log(2.0))
        self.assertGreater(loss_bad.item(), math.log(2.0))
        self.assertEqual(stats_good["accuracy"], 1.0)
        self.assertEqual(stats_bad["accuracy"], 0.0)

    def test_dpo_dataset_generation_and_masking(self) -> None:
        tok = BPETokenizer.train(
            "You are a helpful assistant. What is a rainbow? A colorful arc in the sky.",
            vocab_size=300,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "dpo_prefs.jsonl"
            triples = ensure_dpo_dataset(jsonl_path)
            self.assertGreaterEqual(len(triples), 75)

            for item in triples:
                _, cy = encode_sft_example(
                    [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": item["chosen"]},
                    ],
                    tok,
                    block_size=64,
                )
                _, ry = encode_sft_example(
                    [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": item["rejected"]},
                    ],
                    tok,
                    block_size=64,
                )
                self.assertTrue(any(t != IGNORE_INDEX for t in cy), item)
                self.assertTrue(any(t != IGNORE_INDEX for t in ry), item)


if __name__ == "__main__":
    unittest.main()
