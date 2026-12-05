"""Language model architectures (Step 1 Bigram, Step 2 Self-Attention, Step 3 MiniGPT) and checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tokenizer import load_tokenizer


def filter_logits(
    logits: torch.Tensor, top_k: int | None = None, top_p: float | None = None
) -> torch.Tensor:
    """Filter next-token logits using Top-K and/or Top-P (nucleus) sampling."""
    filtered = logits.clone()

    if top_k is not None and 0 < top_k < filtered.size(-1):
        threshold = torch.topk(filtered, top_k, dim=-1).values[..., -1, None]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Keep the first token that pushes cumulative probability above top_p.
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove = sorted_remove.scatter(dim=-1, index=sorted_indices, src=sorted_remove)
        filtered = filtered.masked_fill(remove, float("-inf"))

    return filtered


class BaseLanguageModel(nn.Module):
    """Shared sampling and probability inspection utilities for causal language models."""

    block_size: int | None = None

    def _crop_context(self, idx: torch.Tensor) -> torch.Tensor:
        if self.block_size is not None and idx.size(1) > self.block_size:
            return idx[:, -self.block_size :]
        return idx

    @torch.no_grad()
    def next_token_probs(
        self,
        idx: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 5,
        sample_top_k: int | None = None,
        sample_top_p: float | None = None,
    ) -> list[tuple[int, float]]:
        """Return the top-k (token_id, probability) predictions for the next token."""
        idx_cond = self._crop_context(idx)
        logits, _ = self(idx_cond)
        last_logits = logits[:, -1, :] / max(temperature, 1e-5)
        last_logits = filter_logits(last_logits, top_k=sample_top_k, top_p=sample_top_p)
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
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> Iterator[int]:
        """Yield one newly sampled token ID per step for streaming responses."""
        temp = max(temperature, 1e-5)
        for _ in range(max_new_tokens):
            idx_cond = self._crop_context(idx)
            logits, _ = self(idx_cond)
            last_logits = logits[:, -1, :] / temp
            last_logits = filter_logits(last_logits, top_k=top_k, top_p=top_p)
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
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Generate max_new_tokens tokens and return the full sequence tensor."""
        tokens = list(
            self.generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
        )
        if not tokens:
            return idx
        generated = torch.tensor([tokens], dtype=idx.dtype, device=idx.device)
        return torch.cat((idx, generated), dim=1)


class BigramLanguageModel(BaseLanguageModel):
    """Step 1: predicts the next token from the single current token only."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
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


class MultiHeadCausalAttention(nn.Module):
    """Multi-head scaled dot-product self-attention with a lower-triangular causal mask."""

    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head

        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Lower-triangular mask prevents position t from attending to future tokens > t.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        q = self.query(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = self.key(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, self.head_size).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        out = (self.attn_dropout(weights) @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))

        if return_weights:
            return out, weights
        return out


class AttentionLanguageModel(BaseLanguageModel):
    """Step 2: token + positional embeddings followed by causal multi-head self-attention."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 64,
        n_head: int = 4,
        block_size: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.block_size = block_size
        self.dropout = dropout

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.attn = MultiHeadCausalAttention(
            n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout
        )
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits (B, T, C) and optional cross-entropy loss."""
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}")

        tok_emb = self.token_embedding_table(idx)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.attn(tok_emb + pos_emb)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, self.vocab_size), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def attention_weights(self, idx: torch.Tensor) -> dict:
        """Return per-head and averaged attention weights for the last query position."""
        idx_cond = self._crop_context(idx)
        _, T = idx_cond.shape
        tok_emb = self.token_embedding_table(idx_cond)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx_cond.device))
        _, weights = self.attn(tok_emb + pos_emb, return_weights=True)

        last_w = weights[0, :, -1, :]  # (n_head, T)
        return {
            "token_ids": idx_cond[0].tolist(),
            "heads": [[round(float(v), 4) for v in row] for row in last_w.tolist()],
            "avg": [round(float(v), 4) for v in last_w.mean(dim=0).tolist()],
        }


class FeedForward(nn.Module):
    """Position-wise MLP expanding n_embd -> 4*n_embd -> n_embd with GELU activation."""

    def __init__(self, n_embd: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-Norm decoder Transformer block: LayerNorm -> Attention -> Residual -> LayerNorm -> MLP -> Residual."""

    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadCausalAttention(
            n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout
        )
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd=n_embd, dropout=dropout)

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_weights:
            attn_out, weights = self.attn(self.ln1(x), return_weights=True)
            x = x + attn_out
            x = x + self.ffwd(self.ln2(x))
            return x, weights
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(BaseLanguageModel):
    """Step 3: Full decoder-only GPT-style Transformer language model."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 3,
        block_size: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout = dropout

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    n_embd=n_embd, n_head=n_head, block_size=block_size, dropout=dropout
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits (B, T, C) and optional cross-entropy loss."""
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}")

        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = self.emb_dropout(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, self.vocab_size), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def attention_weights(self, idx: torch.Tensor, layer: int = -1) -> dict:
        """Return per-head and averaged attention weights from the target Transformer layer."""
        idx_cond = self._crop_context(idx)
        _, T = idx_cond.shape
        tok_emb = self.token_embedding_table(idx_cond)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx_cond.device))
        x = self.emb_dropout(tok_emb + pos_emb)

        target_layer = layer % self.n_layer
        captured_weights = None
        for idx_layer, block in enumerate(self.blocks):
            if idx_layer == target_layer:
                x, captured_weights = block(x, return_weights=True)
            else:
                x = block(x)

        assert captured_weights is not None
        last_w = captured_weights[0, :, -1, :]  # (n_head, T)
        return {
            "token_ids": idx_cond[0].tolist(),
            "heads": [[round(float(v), 4) for v in row] for row in last_w.tolist()],
            "avg": [round(float(v), 4) for v in last_w.mean(dim=0).tolist()],
            "layer": target_layer,
            "n_layer": self.n_layer,
        }


def load_checkpoint(
    path: str | Path, device: str = "cpu"
) -> tuple[BaseLanguageModel, object, dict]:
    """Load a self-contained .pt checkpoint into an eval-mode model and tokenizer."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    tok_state = checkpoint["tokenizer"]
    tokenizer = load_tokenizer(tok_state)

    config = checkpoint.get("config", {})
    vocab_size = config.get("vocab_size", tokenizer.vocab_size)
    model_type = checkpoint.get("model_type", "bigram")

    if model_type == "bigram":
        model: BaseLanguageModel = BigramLanguageModel(vocab_size=vocab_size)
    elif model_type == "attention":
        model = AttentionLanguageModel(
            vocab_size=vocab_size,
            n_embd=config["n_embd"],
            n_head=config["n_head"],
            block_size=config["block_size"],
            dropout=config.get("dropout", 0.0),
        )
    elif model_type == "gpt":
        model = MiniGPT(
            vocab_size=vocab_size,
            n_embd=config["n_embd"],
            n_head=config["n_head"],
            n_layer=config["n_layer"],
            block_size=config["block_size"],
            dropout=config.get("dropout", 0.0),
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {
        "step_name": checkpoint.get("step_name", Path(path).stem),
        "model_type": model_type,
        "tokenizer_type": tok_state.get("type", "char"),
        "metrics": checkpoint.get("metrics", {}),
        "config": config,
        "vocab_size": vocab_size,
    }
    return model, tokenizer, meta
