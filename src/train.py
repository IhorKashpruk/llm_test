"""Device-agnostic training script for Step 1 (Bigram Language Model)."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import torch

from src.model import BigramLanguageModel
from src.tokenizer import CharTokenizer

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


@torch.no_grad()
def estimate_loss(
    model: BigramLanguageModel,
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
    model: BigramLanguageModel,
    tokenizer: CharTokenizer,
    step_name: str,
    metrics: dict,
) -> None:
    """Save model weights, tokenizer state, and training metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step_name": step_name,
        "model_type": "bigram",
        "config": {"vocab_size": tokenizer.vocab_size},
        "tokenizer": tokenizer.state_dict(),
        "model_state_dict": model.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, path)
    print(f"Saved checkpoint: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Step 1 Bigram Language Model")
    parser.add_argument("--data", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(f"Using device: {device}")

    text = ensure_dataset(args.data)
    tokenizer = CharTokenizer.from_text(text)
    print(f"Dataset chars: {len(text):,} | Vocab size: {tokenizer.vocab_size}")

    data_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data_ids))
    splits = {"train": data_ids[:n], "val": data_ids[n:]}

    model = BigramLanguageModel(vocab_size=tokenizer.vocab_size).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    # Evaluate and save the untrained baseline so you can compare it in the Web UI.
    init_losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
    print(
        f"step 0 (untrained): train loss {init_losses['train']:.4f}, "
        f"val loss {init_losses['val']:.4f}"
    )
    save_checkpoint(
        args.out_dir / "step1_bigram_untrained.pt",
        model,
        tokenizer,
        step_name="Step 1: Bigram (Untrained)",
        metrics={
            "train_loss": round(init_losses["train"], 4),
            "val_loss": round(init_losses["val"], 4),
            "steps": 0,
            "device": device,
        },
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(1, args.steps + 1):
        xb, yb = get_batch(splits["train"], args.batch_size, args.block_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
            print(
                f"step {step:4d}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f}"
            )

    final_losses = estimate_loss(model, splits, args.batch_size, args.block_size, device)
    save_checkpoint(
        args.out_dir / "step1_bigram_trained.pt",
        model,
        tokenizer,
        step_name="Step 1: Bigram (Trained)",
        metrics={
            "train_loss": round(final_losses["train"], 4),
            "val_loss": round(final_losses["val"], 4),
            "steps": args.steps,
            "device": device,
        },
    )

    model.eval()
    seed_ids = torch.tensor([[tokenizer.encode("\n")[0]]], dtype=torch.long, device=device)
    sample = tokenizer.decode(model.generate(seed_ids, max_new_tokens=200)[0].tolist())
    print("\n--- Sample generation (trained) ---")
    print(sample)


if __name__ == "__main__":
    main()
