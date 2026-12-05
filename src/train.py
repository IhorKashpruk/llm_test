"""Device-agnostic training script for Step 1 (Bigram), Step 2 (Self-Attention), and Step 3 (MiniGPT)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
import urllib.request

import torch

from src.model import (
    AttentionLanguageModel,
    BaseLanguageModel,
    BigramLanguageModel,
    MiniGPT,
    ModernLLM,
)
from src.tokenizer import BPETokenizer, CharTokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def pick_device(requested: str | None = None) -> str:
    """Choose the best available compute device (CUDA -> MPS -> CPU)."""
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_dataset(data_path: Path) -> str:
    """Load training text from disk, downloading TinyShakespeare if missing."""
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Dataset not found at {data_path}. Downloading TinyShakespeare...")
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, data_path)
    return data_path.read_text(encoding="utf-8")


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) sequences."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine learning-rate decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    decay_ratio = (step - warmup_steps) / decay_steps
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(
    model: BaseLanguageModel,
    splits: dict[str, torch.Tensor],
    batch_size: int,
    block_size: int,
    device: str,
    eval_iters: int = 100,
) -> dict[str, float]:
    """Average cross-entropy loss across eval_iters batches for train and val splits."""
    model.eval()
    losses: dict[str, float] = {}
    for split_name, split_data in splits.items():
        batch_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, batch_size, block_size, device)
            _, loss = model(xb, yb)
            batch_losses[k] = loss.item()
        losses[split_name] = float(batch_losses.mean().item())
    model.train()
    return losses


def save_checkpoint(
    path: Path,
    model: BaseLanguageModel,
    tokenizer: CharTokenizer | BPETokenizer,
    model_type: str,
    config: dict,
    step_name: str,
    metrics: dict,
) -> None:
    """Save model weights, tokenizer state, and training metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step_name": step_name,
        "model_type": model_type,
        "config": config,
        "tokenizer": tokenizer.state_dict(),
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, path)
    print(f"Saved checkpoint: {path}")


def build_model_and_config(
    args: argparse.Namespace, vocab_size: int
) -> tuple[BaseLanguageModel, dict, str, str]:
    """Instantiate the requested model architecture and checkpoint naming metadata."""
    is_bpe = getattr(args, "tokenizer", "char") == "bpe"

    if args.model == "bigram":
        config = {"vocab_size": vocab_size}
        model: BaseLanguageModel = BigramLanguageModel(vocab_size=vocab_size)
        prefix = "step4_bpe_bigram" if is_bpe else "step1_bigram"
        title = "Step 4: BPE Bigram" if is_bpe else "Step 1: Bigram"
        return model, config, prefix, title

    if args.model == "attention":
        config = {
            "vocab_size": vocab_size,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "block_size": args.block_size,
            "dropout": args.dropout,
        }
        model = AttentionLanguageModel(**config)
        prefix = "step4_bpe_attention" if is_bpe else "step2_attention"
        title = "Step 4: BPE Self-Attention" if is_bpe else "Step 2: Self-Attention"
        return model, config, prefix, title

    if args.model == "gpt":
        config = {
            "vocab_size": vocab_size,
            "n_embd": args.n_embd,
            "n_head": args.n_head,
            "n_layer": args.n_layer,
            "block_size": args.block_size,
            "dropout": args.dropout,
        }
        model = MiniGPT(**config)
        prefix = "step4_bpe_minigpt" if is_bpe else "step3_minigpt"
        title = "Step 4: BPE MiniGPT" if is_bpe else "Step 3: MiniGPT"
        return model, config, prefix, title

    config = {
        "vocab_size": vocab_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "block_size": args.block_size,
        "dropout": args.dropout,
        "rope_base": 10000.0,
    }
    model = ModernLLM(**config)
    return model, config, "step5_modern", "Step 5: Modern LLM"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Train Mini-LLM (Bigram / Attention / MiniGPT / ModernLLM)"
    )
    parser.add_argument("--model", choices=["bigram", "attention", "gpt", "modern"], default="bigram")
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.block_size is None:
        args.block_size = 8 if args.model == "bigram" else 64
    if args.lr is None:
        args.lr = {"bigram": 1e-2, "attention": 3e-3, "gpt": 2e-3, "modern": 2e-3}[args.model]
    if args.dropout is None:
        args.dropout = 0.1 if args.model in ("gpt", "modern") else 0.0
    if args.warmup_steps is None:
        args.warmup_steps = min(100, args.steps // 10) if args.model in ("gpt", "modern") else 0
    if args.min_lr is None:
        args.min_lr = args.lr * 0.1 if args.model in ("gpt", "modern") else args.lr

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(
        f"Model: {args.model} | Device: {device} | Block size: {args.block_size} | "
        f"LR: {args.lr} -> {args.min_lr} (warmup {args.warmup_steps})"
    )

    text = ensure_dataset(args.data)
    if args.tokenizer == "bpe":
        t_tok = time.time()
        tokenizer: CharTokenizer | BPETokenizer = BPETokenizer.train(
            text, vocab_size=args.vocab_size
        )
        encoded_list = tokenizer.encode(text, allow_special=False)
        compression = round(len(text) / max(len(encoded_list), 1), 2)
        print(
            f"Tokenizer: BPE | Vocab size: {tokenizer.vocab_size} | "
            f"Tokens: {len(encoded_list):,} ({compression:.2f} chars/token) | "
            f"Trained in {time.time() - t_tok:.2f}s"
        )
    else:
        tokenizer = CharTokenizer.from_text(text)
        encoded_list = tokenizer.encode(text)
        compression = 1.0
        print(f"Dataset chars: {len(text):,} | Vocab size: {tokenizer.vocab_size}")

    data_ids = torch.tensor(encoded_list, dtype=torch.long)
    n = int(0.9 * len(data_ids))
    splits = {"train": data_ids[:n], "val": data_ids[n:]}

    model, config, file_prefix, display_prefix = build_model_and_config(args, tokenizer.vocab_size)
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    init_losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
    print(
        f"step 0 (untrained): train loss {init_losses['train']:.4f}, "
        f"val loss {init_losses['val']:.4f}"
    )
    save_checkpoint(
        args.out_dir / f"{file_prefix}_untrained.pt",
        model,
        tokenizer,
        model_type=args.model,
        config=config,
        step_name=f"{display_prefix} (Untrained)",
        metrics={
            "train_loss": round(init_losses["train"], 4),
            "val_loss": round(init_losses["val"], 4),
            "steps": 0,
            "device": device,
            "tokenizer_type": args.tokenizer,
            "compression_ratio": compression,
        },
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    t_start = time.time()

    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_batch(splits["train"], args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
            elapsed = time.time() - t_start
            print(
                f"step {step:4d}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f} | lr {lr:.6f} | {elapsed:.1f}s"
            )

    final_losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
    save_checkpoint(
        args.out_dir / f"{file_prefix}_trained.pt",
        model,
        tokenizer,
        model_type=args.model,
        config=config,
        step_name=f"{display_prefix} (Trained)",
        metrics={
            "train_loss": round(final_losses["train"], 4),
            "val_loss": round(final_losses["val"], 4),
            "steps": args.steps,
            "device": device,
            "tokenizer_type": args.tokenizer,
            "compression_ratio": compression,
        },
    )

    model.eval()
    seed_ids = torch.tensor([[tokenizer.encode("\n")[0]]], dtype=torch.long, device=device)
    sample = tokenizer.decode(
        model.generate(seed_ids, max_new_tokens=200, top_k=20)[0].tolist()
    )
    print("\n--- Sample generation (trained) ---")
    print(sample)


if __name__ == "__main__":
    main()
