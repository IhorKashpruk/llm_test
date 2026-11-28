"""Step 1 Bigram Language Model and checkpoint loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tokenizer import CharTokenizer


class BigramLanguageModel(nn.Module):
    """Simplest possible neural language model: predicts next token from current token only."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        # Row i directly holds the raw logits (unnormalized log-probabilities)
        # for what token comes after token i.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits (B, T, C) and optional cross-entropy loss."""
        logits = self.token_embedding_table(idx)  # (B, T, C)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def next_token_probs(
        self, idx: torch.Tensor, temperature: float = 1.0, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Return the top-k (token_id, probability) predictions for the next token."""
        logits, _ = self(idx)
        last_logits = logits[:, -1, :] / max(temperature, 1e-5)
        probs = F.softmax(last_logits, dim=-1)[0]
        k = min(top_k, probs.numel())
        top_probs, top_ids = torch.topk(probs, k=k)
        return [
            (int(token_id), float(prob))
            for token_id, prob in zip(top_ids.tolist(), top_probs.tolist())
        ]

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
    ) -> Iterator[int]:
        """Yield one newly sampled token ID per step for streaming responses."""
        temp = max(temperature, 1e-5)
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            # Focus only on the last time step: (B, C)
            last_logits = logits[:, -1, :] / temp
            probs = F.softmax(last_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            yield int(idx_next[0, 0].item())

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Generate max_new_tokens tokens and return the full sequence tensor."""
        tokens = list(self.generate_stream(idx, max_new_tokens=max_new_tokens, temperature=temperature))
        if not tokens:
            return idx
        generated = torch.tensor([tokens], dtype=idx.dtype, device=idx.device)
        return torch.cat((idx, generated), dim=1)


def load_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[BigramLanguageModel, CharTokenizer, dict]:
    """Load a self-contained .pt checkpoint into an eval-mode model and tokenizer."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    tokenizer = CharTokenizer.from_state_dict(checkpoint["tokenizer"])

    config = checkpoint.get("config", {})
    vocab_size = config.get("vocab_size", tokenizer.vocab_size)
    model = BigramLanguageModel(vocab_size=vocab_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {
        "step_name": checkpoint.get("step_name", Path(path).stem),
        "model_type": checkpoint.get("model_type", "bigram"),
        "metrics": checkpoint.get("metrics", {}),
        "config": config,
        "vocab_size": vocab_size,
    }
    return model, tokenizer, meta
