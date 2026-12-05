"""Step 7: Supervised Fine-Tuning (SFT) to turn a pre-trained base model into an assistant."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch

from src.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    encode_sft_example,
    format_conversation,
)
from src.model import BaseLanguageModel, load_checkpoint
from src.sft_data import ensure_sft_dataset
from src.train import compute_perplexity, get_lr, pick_device, save_checkpoint


def get_sft_batch(
    x_data: torch.Tensor, y_data: torch.Tensor, batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random mini-batch of padded/masked SFT sequences."""
    ix = torch.randint(0, x_data.size(0), (batch_size,))
    return x_data[ix].to(device), y_data[ix].to(device)


@torch.no_grad()
def estimate_sft_loss(
    model: BaseLanguageModel,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    batch_size: int,
    device: str,
    eval_iters: int = 25,
) -> dict[str, float]:
    """Average assistant-only cross-entropy loss across eval_iters batches."""
    model.eval()
    losses: dict[str, float] = {}
    for split_name, (x_split, y_split) in splits.items():
        batch_losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_sft_batch(x_split, y_split, batch_size, device)
            _, loss = model(xb, yb)
            batch_losses[k] = loss.item()
        losses[split_name] = float(batch_losses.mean().item())
    model.train()
    return losses


def generate_chat_reply(
    model: BaseLanguageModel,
    tokenizer: object,
    user_prompt: str,
    device: str,
    max_new_tokens: int = 64,
) -> str:
    """Format a user prompt with chat tokens and generate an assistant reply."""
    prompt_str = format_conversation(
        [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt_str, allow_special=True)
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens["<|eos|>"]
    out_ids = list(
        model.generate_stream(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_k=20,
            top_p=0.9,
            eos_token_id=eos_id,
        )
    )
    return tokenizer.decode(out_ids).strip()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Step 7: Supervised Fine-Tuning (SFT)")
    parser.add_argument("--base", type=Path, default=Path("checkpoints/step6_tinystories_base.pt"))
    parser.add_argument("--sft-data", type=Path, default=Path("data/sft_chat.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/step7_sft_assistant.pt"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-interval", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(f"Loading base checkpoint: {args.base} | Device: {device}")

    model, tokenizer, meta = load_checkpoint(args.base, device=device)
    specials = getattr(tokenizer, "special_tokens", {})
    for required in ("<|system|>", "<|user|>", "<|assistant|>", "<|eos|>"):
        if required not in specials:
            raise ValueError(f"Base tokenizer missing required chat token {required}")

    block_size = getattr(model, "block_size", None) or meta["config"]["block_size"]
    conversations = ensure_sft_dataset(args.sft_data)

    encoded_x: list[list[int]] = []
    encoded_y: list[list[int]] = []
    for msgs in conversations:
        x_ids, y_ids = encode_sft_example(msgs, tokenizer, block_size=block_size)
        if any(t != IGNORE_INDEX for t in y_ids):
            encoded_x.append(x_ids)
            encoded_y.append(y_ids)

    all_x = torch.tensor(encoded_x, dtype=torch.long)
    all_y = torch.tensor(encoded_y, dtype=torch.long)
    perm = torch.randperm(all_x.size(0))
    all_x = all_x[perm]
    all_y = all_y[perm]

    n_train = max(1, min(int(0.9 * all_x.size(0)), all_x.size(0) - 4))
    splits = {
        "train": (all_x[:n_train], all_y[:n_train]),
        "val": (all_x[n_train:], all_y[n_train:]),
    }
    print(
        f"SFT examples: {all_x.size(0)} (train {n_train}, val {all_x.size(0) - n_train}) | "
        f"block_size {block_size}"
    )

    init_losses = estimate_sft_loss(model, splits, args.batch_size, device)
    print(
        f"step 0 (base): train loss {init_losses['train']:.4f}, "
        f"val loss {init_losses['val']:.4f} (ppl {compute_perplexity(init_losses['val']):.2f})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    t_start = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        xb, yb = get_sft_batch(splits["train"][0], splits["train"][1], args.batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            losses = estimate_sft_loss(model, splits, args.batch_size, device)
            val_ppl = compute_perplexity(losses["val"])
            print(
                f"step {step:4d}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f} (ppl {val_ppl:6.2f}) | "
                f"lr {lr:.6f} | {time.time() - t_start:.1f}s"
            )

    final_losses = estimate_sft_loss(model, splits, args.batch_size, device)
    save_checkpoint(
        args.out,
        model,
        tokenizer,
        model_type=meta["model_type"],
        config=meta["config"],
        step_name="Step 7: SFT Assistant",
        metrics={
            "stage": "sft",
            "chat_mode": True,
            "base_checkpoint": str(args.base),
            "dataset": "sft_chat",
            "train_loss": round(final_losses["train"], 4),
            "val_loss": round(final_losses["val"], 4),
            "train_ppl": round(compute_perplexity(final_losses["train"]), 2),
            "val_ppl": round(compute_perplexity(final_losses["val"]), 2),
            "steps": args.steps,
            "device": device,
            "tokenizer_type": meta.get("tokenizer_type", "bpe"),
        },
    )

    model.eval()
    base_model, _, _ = load_checkpoint(args.base, device=device)
    print("\n--- Base vs. SFT Comparison ---")
    for test_prompt in ("Hello!", "What color is the sky?", "Tell me a short story about a cat."):
        base_ids = torch.tensor([tokenizer.encode(test_prompt)], dtype=torch.long, device=device)
        base_out = tokenizer.decode(
            list(base_model.generate_stream(base_ids, max_new_tokens=30, temperature=0.7, top_k=20))
        ).strip()
        sft_out = generate_chat_reply(model, tokenizer, test_prompt, device=device)
        print(f"User: {test_prompt}")
        print(f"  Base: {base_out}")
        print(f"  SFT : {sft_out}")


if __name__ == "__main__":
    main()
