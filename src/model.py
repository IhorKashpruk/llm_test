"""Language model architectures (Steps 1-5: Bigram, Attention, MiniGPT, ModernLLM) and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tokenizer import load_tokenizer


def apply_repetition_penalty(
    logits: torch.Tensor,
    seen_ids: list[int] | set[int],
    penalty: float = 1.0,
) -> torch.Tensor:
    """Discourage repeating tokens that already appeared in the prompt or output."""
    if penalty <= 1.0 or not seen_ids:
        return logits
    adjusted = logits.clone()
    vocab_size = adjusted.size(-1)
    unique_ids = [tid for tid in set(seen_ids) if 0 <= tid < vocab_size]
    if not unique_ids:
        return adjusted
    idx_tensor = torch.tensor(unique_ids, dtype=torch.long, device=adjusted.device)
    selected = adjusted.index_select(dim=-1, index=idx_tensor)
    penalized = torch.where(selected > 0, selected / penalty, selected * penalty)
    adjusted[..., idx_tensor] = penalized
    return adjusted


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

    @staticmethod
    def top_probs_from_logits(
        last_logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 5,
        sample_top_k: int | None = None,
        sample_top_p: float | None = None,
    ) -> list[tuple[int, float]]:
        """Return the top-k (token_id, probability) predictions from final-step logits."""
        scaled = last_logits.float() / max(temperature, 1e-5)
        filtered = filter_logits(scaled, top_k=sample_top_k, top_p=sample_top_p)
        probs = F.softmax(filtered, dim=-1)[0]
        k = min(top_k, probs.numel())
        top_probs, top_ids = torch.topk(probs, k=k)
        return [
            (int(token_id), float(prob))
            for token_id, prob in zip(top_ids.tolist(), top_probs.tolist())
        ]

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
        return self.top_probs_from_logits(
            logits[:, -1, :],
            temperature=temperature,
            top_k=top_k,
            sample_top_k=sample_top_k,
            sample_top_p=sample_top_p,
        )

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> Iterator[int]:
        """Yield one newly sampled token ID per step for streaming responses."""
        temp = max(temperature, 1e-5)
        seen_ids = idx[0].tolist()
        for _ in range(max_new_tokens):
            idx_cond = self._crop_context(idx)
            logits, _ = self(idx_cond)
            last_logits = apply_repetition_penalty(
                logits[:, -1, :], seen_ids, penalty=repetition_penalty
            )
            last_logits = filter_logits(last_logits / temp, top_k=top_k, top_p=top_p)
            probs = F.softmax(last_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            token_id = int(idx_next[0, 0].item())
            if eos_token_id is not None and token_id == eos_token_id:
                break
            seen_ids.append(token_id)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            yield token_id

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Generate max_new_tokens tokens and return the full sequence tensor."""
        tokens = list(
            self.generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                repetition_penalty=repetition_penalty,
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
            loss = F.cross_entropy(
                logits.view(B * T, self.vocab_size), targets.view(B * T), ignore_index=-100
            )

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
            loss = F.cross_entropy(
                logits.view(B * T, self.vocab_size), targets.view(B * T), ignore_index=-100
            )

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


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama / Gemma / Qwen)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_size: int, max_seq_len: int, base: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine rotation tables for Rotary Positional Embeddings (RoPE)."""
    if head_size % 2 != 0:
        raise ValueError(f"head_size ({head_size}) must be even for RoPE")
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_size, 2, dtype=torch.float32, device=device) / head_size)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, style: str = "interleaved"
) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor of shape (B, H, T, D)."""
    c = cos.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    s = sin.to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    if style == "neox":
        half = x.size(-1) // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def _cpu_bf16_prefill_linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Use FP32 GEMM for multi-token CPU prefill on BF16 weights (much faster on AVX2 CPUs)."""
    if x.size(1) > 1 and layer.weight.dtype == torch.bfloat16 and x.device.type == "cpu":
        bias = layer.bias.float() if layer.bias is not None else None
        return F.linear(x.float(), layer.weight.float(), bias).to(x.dtype)
    return layer(x)


class SwiGLU(nn.Module):
    """SwiGLU gated MLP: w_down(SiLU(w_gate(x)) * w_up(x))."""

    def __init__(
        self, n_embd: int, hidden_dim: int | None = None, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            hidden_dim = ((int(8 * n_embd / 3) + 7) // 8) * 8
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = _cpu_bf16_prefill_linear(self.w_gate, x)
        up = _cpu_bf16_prefill_linear(self.w_up, x)
        if x.size(1) > 1 and x.dtype == torch.bfloat16 and x.device.type == "cpu":
            act = F.silu(gate.float()).to(x.dtype) * up
        else:
            act = F.silu(gate) * up
        return self.dropout(_cpu_bf16_prefill_linear(self.w_down, act))


class ModernCausalAttention(nn.Module):
    """Causal multi-head / grouped-query attention (GQA) with RoPE and sliding KV-cache."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        n_kv_head: int | None = None,
        rope_style: str = "interleaved",
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_head if n_kv_head is None else n_kv_head
        if n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        self.n_rep = n_head // self.n_kv_head
        self.head_size = n_embd // n_head
        self.block_size = block_size
        self.rope_style = rope_style

        self.query = nn.Linear(n_embd, n_embd, bias=qkv_bias)
        self.key = nn.Linear(n_embd, self.n_kv_head * self.head_size, bias=qkv_bias)
        self.value = nn.Linear(n_embd, self.n_kv_head * self.head_size, bias=qkv_bias)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        B, T, C = x.shape

        q = _cpu_bf16_prefill_linear(self.query, x).view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = _cpu_bf16_prefill_linear(self.key, x).view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)
        v = _cpu_bf16_prefill_linear(self.value, x).view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin, style=self.rope_style)
        k = apply_rope(k, rope_cos, rope_sin, style=self.rope_style)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        if use_cache and k.size(2) > self.block_size:
            k = k[:, :, -self.block_size :, :]
            v = v[:, :, -self.block_size :, :]

        present_kv = (k, v) if use_cache else None

        use_f32_attn = T > 1 and x.dtype == torch.bfloat16 and x.device.type == "cpu"
        total_k = k.size(2)
        if not return_weights and not self.training and (T == 1 or total_k == T):
            q_a = q.float() if use_f32_attn else q
            k_a = k.float() if use_f32_attn else k
            v_a = v.float() if use_f32_attn else v
            out = F.scaled_dot_product_attention(
                q_a, k_a, v_a, is_causal=(T > 1 and total_k == T), enable_gqa=(self.n_rep > 1)
            )
            if use_f32_attn:
                out = out.to(x.dtype)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
            out = self.resid_dropout(_cpu_bf16_prefill_linear(self.proj, out))
            return out, present_kv, None

        k_exp = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_exp = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        q_m = q.float() if use_f32_attn else q
        k_m = k_exp.float() if use_f32_attn else k_exp
        v_m = v_exp.float() if use_f32_attn else v_exp

        scores = (q_m @ k_m.transpose(-2, -1)) * (self.head_size ** -0.5)
        if T > 1:
            cache_past_len = total_k - T
            q_pos = torch.arange(T, device=x.device).unsqueeze(1) + cache_past_len
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = self.attn_dropout(weights) @ v_m
        if use_f32_attn:
            out = out.to(x.dtype)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(_cpu_bf16_prefill_linear(self.proj, out))

        return out, present_kv, (weights if return_weights else None)


class ModernBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE/GQA attention and SwiGLU MLP."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        n_kv_head: int | None = None,
        ffn_dim: int | None = None,
        norm_eps: float = 1e-6,
        rope_style: str = "interleaved",
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(n_embd, eps=norm_eps)
        self.attn = ModernCausalAttention(
            n_embd=n_embd,
            n_head=n_head,
            block_size=block_size,
            dropout=dropout,
            n_kv_head=n_kv_head,
            rope_style=rope_style,
            qkv_bias=qkv_bias,
        )
        self.norm2 = RMSNorm(n_embd, eps=norm_eps)
        self.ffwd = SwiGLU(n_embd=n_embd, hidden_dim=ffn_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        attn_out, present_kv, weights = self.attn(
            self.norm1(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            past_kv=past_kv,
            use_cache=use_cache,
            return_weights=return_weights,
        )
        x = x + attn_out
        x = x + self.ffwd(self.norm2(x))
        return x, present_kv, weights


class ModernLLM(BaseLanguageModel):
    """Steps 5 & 10: Modern decoder-only LLM (RMSNorm, RoPE, GQA, SwiGLU, Weight Tying, KV Cache)."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 3,
        block_size: int = 64,
        dropout: float = 0.1,
        rope_base: float = 10000.0,
        n_kv_head: int | None = None,
        ffn_dim: int | None = None,
        norm_eps: float = 1e-6,
        rope_style: str = "interleaved",
        tie_embeddings: bool = False,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_head if n_kv_head is None else n_kv_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.dropout = dropout
        self.rope_base = rope_base
        self.ffn_dim = ffn_dim
        self.norm_eps = norm_eps
        self.rope_style = rope_style
        self.tie_embeddings = tie_embeddings
        self.qkv_bias = qkv_bias

        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                ModernBlock(
                    n_embd=n_embd,
                    n_head=n_head,
                    block_size=block_size,
                    dropout=dropout,
                    n_kv_head=self.n_kv_head,
                    ffn_dim=ffn_dim,
                    norm_eps=norm_eps,
                    rope_style=rope_style,
                    qkv_bias=qkv_bias,
                )
                for _ in range(n_layer)
            ]
        )
        self.norm_f = RMSNorm(n_embd, eps=norm_eps)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(n_embd // n_head, block_size * 2, base=rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        if tie_embeddings:
            self.lm_head.weight = self.token_embedding_table.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def _get_rope(
        self, pos_offset: int, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = pos_offset + seq_len
        if needed > self.rope_cos.size(0) or self.rope_cos.device != device:
            new_len = max(needed, self.block_size * 2)
            cos, sin = precompute_rope_freqs(
                self.n_embd // self.n_head, new_len, base=self.rope_base, device=device
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return (
            self.rope_cos[pos_offset : pos_offset + seq_len],
            self.rope_sin[pos_offset : pos_offset + seq_len],
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        return_last_attn: bool = False,
        last_token_only: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]
        | tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]], dict]
    ):
        B, T = idx.shape
        if not use_cache and T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}")

        rope_cos, rope_sin = self._get_rope(pos_offset, T, idx.device)
        x = self.emb_dropout(self.token_embedding_table(idx))

        present_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        captured_weights = None
        last_layer_idx = self.n_layer - 1
        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            want_attn = use_cache and return_last_attn and i == last_layer_idx
            x, present_kv, weights = block(
                x,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                past_kv=layer_past,
                use_cache=use_cache,
                return_weights=want_attn,
            )
            if use_cache and present_kv is not None:
                present_kvs.append(present_kv)
            if want_attn:
                captured_weights = weights

        if last_token_only and targets is None:
            logits = self.lm_head(self.norm_f(x[:, -1:, :]))
        else:
            logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(B * T, self.vocab_size), targets.view(B * T), ignore_index=-100
            )

        if use_cache and return_last_attn:
            assert captured_weights is not None
            last_w = captured_weights[0, :, -1, :]
            attn_dict = {
                "token_ids": idx[0].tolist(),
                "heads": [[round(float(v), 4) for v in row] for row in last_w.tolist()],
                "avg": [round(float(v), 4) for v in last_w.mean(dim=0).tolist()],
                "layer": last_layer_idx,
                "n_layer": self.n_layer,
            }
            return logits, loss, present_kvs, attn_dict
        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @torch.no_grad()
    def attention_weights(self, idx: torch.Tensor, layer: int = -1) -> dict:
        """Return per-head and averaged attention weights from the target ModernBlock."""
        idx_cond = self._crop_context(idx)
        _, T = idx_cond.shape
        rope_cos, rope_sin = self._get_rope(0, T, idx_cond.device)
        x = self.emb_dropout(self.token_embedding_table(idx_cond))

        target_layer = layer % self.n_layer
        captured_weights = None
        for idx_layer, block in enumerate(self.blocks):
            x, _, weights = block(
                x,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                return_weights=(idx_layer == target_layer),
            )
            if idx_layer == target_layer:
                captured_weights = weights

        assert captured_weights is not None
        last_w = captured_weights[0, :, -1, :]
        return {
            "token_ids": idx_cond[0].tolist(),
            "heads": [[round(float(v), 4) for v in row] for row in last_w.tolist()],
            "avg": [round(float(v), 4) for v in last_w.mean(dim=0).tolist()],
            "layer": target_layer,
            "n_layer": self.n_layer,
        }

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
        prefilled: tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], int] | None = None,
        cache_out: dict | None = None,
    ) -> Iterator[int]:
        """Yield tokens using KV-cached incremental decoding (or uncached when use_cache=False)."""
        if not use_cache:
            yield from super().generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                repetition_penalty=repetition_penalty,
            )
            return

        if max_new_tokens <= 0:
            return

        temp = max(temperature, 1e-5)
        idx_cond = self._crop_context(idx)
        seen_ids = idx_cond[0].tolist()
        if prefilled is not None:
            logits, past_kvs, pos = prefilled
        else:
            logits, _, past_kvs = self(
                idx_cond, use_cache=True, pos_offset=0, last_token_only=True
            )
            pos = idx_cond.size(1)
        cache_ids = seen_ids[-self.block_size :] if cache_out is not None else []
        if cache_out is not None:
            cache_out["past_kvs"] = past_kvs
            cache_out["token_ids"] = cache_ids

        for step in range(max_new_tokens):
            last_logits = apply_repetition_penalty(
                logits[:, -1, :].float(), seen_ids, penalty=repetition_penalty
            )
            last_logits = filter_logits(last_logits / temp, top_k=top_k, top_p=top_p)
            probs = F.softmax(last_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            token_id = int(idx_next[0, 0].item())
            if eos_token_id is not None and token_id == eos_token_id:
                break
            seen_ids.append(token_id)
            yield token_id

            if step + 1 < max_new_tokens:
                logits, _, past_kvs = self(
                    idx_next, past_kvs=past_kvs, use_cache=True, pos_offset=pos
                )
                pos += 1
                if cache_out is not None:
                    cache_ids.append(token_id)
                    if len(cache_ids) > self.block_size:
                        cache_ids = cache_ids[-self.block_size :]
                    cache_out["past_kvs"] = past_kvs
                    cache_out["token_ids"] = cache_ids

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 150,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        eos_token_id: int | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Generate max_new_tokens tokens with optional KV cache and return full sequence."""
        tokens = list(
            self.generate_stream(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                use_cache=use_cache,
                eos_token_id=eos_token_id,
                repetition_penalty=repetition_penalty,
            )
        )
        if not tokens:
            return idx
        generated = torch.tensor([tokens], dtype=idx.dtype, device=idx.device)
        return torch.cat((idx, generated), dim=1)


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
    elif model_type == "modern":
        with torch.device("meta"):
            model = ModernLLM(
                vocab_size=vocab_size,
                n_embd=config["n_embd"],
                n_head=config["n_head"],
                n_layer=config["n_layer"],
                block_size=config["block_size"],
                dropout=config.get("dropout", 0.0),
                rope_base=config.get("rope_base", 10000.0),
                n_kv_head=config.get("n_kv_head"),
                ffn_dim=config.get("ffn_dim"),
                norm_eps=config.get("norm_eps", 1e-6),
                rope_style=config.get("rope_style", "interleaved"),
                tie_embeddings=config.get("tie_embeddings", False),
                qkv_bias=config.get("qkv_bias", False),
            )
        model.load_state_dict(checkpoint["model_state_dict"], assign=True)
        if config.get("tie_embeddings", False):
            model.lm_head.weight = model.token_embedding_table.weight
        cos, sin = precompute_rope_freqs(
            model.n_embd // model.n_head,
            model.block_size * 2,
            base=model.rope_base,
            device=torch.device(device),
        )
        model.register_buffer("rope_cos", cos, persistent=False)
        model.register_buffer("rope_sin", sin, persistent=False)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    if model_type != "modern":
        model.load_state_dict(checkpoint["model_state_dict"])
    if device != "cpu":
        model.to(device)
    if (
        model_type == "modern"
        and torch.device(device).type == "cuda"
        and model.token_embedding_table.weight.dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        model.half()
        if config.get("tie_embeddings", False):
            model.lm_head.weight = model.token_embedding_table.weight
    model.eval()

    meta = {
        "step_name": checkpoint.get("step_name", Path(path).stem),
        "model_type": model_type,
        "tokenizer_type": tok_state.get("type", "char"),
        "chat_template": checkpoint.get("metrics", {}).get("chat_template", "mini"),
        "metrics": checkpoint.get("metrics", {}),
        "config": config,
        "vocab_size": vocab_size,
    }
    return model, tokenizer, meta
