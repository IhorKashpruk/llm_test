"""Step 8: Alignment with Direct Preference Optimization (DPO + NLL anchor) from scratch."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

from src.chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    IGNORE_INDEX,
    encode_sft_example,
    format_conversation,
)
from src.dpo_data import ensure_dpo_dataset
from src.model import BaseLanguageModel, load_checkpoint
from src.train import get_lr, pick_device, save_checkpoint


def sequence_logprobs_and_nll(
    model: BaseLanguageModel, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sequence summed assistant log-probs (B,) and mean assistant NLL."""
    logits, _ = model(x)
    log_probs = F.log_softmax(logits, dim=-1)
    mask = y != IGNORE_INDEX
    safe_y = y.masked_fill(~mask, 0)
    token_lp = log_probs.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1) * mask
    seq_lp = token_lp.sum(dim=-1)
    mean_nll = -token_lp.sum() / mask.sum().clamp_min(1)
    return seq_lp, mean_nll


def sequence_logprobs(
    model: BaseLanguageModel, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Sum token log-probabilities over unmasked (assistant) target positions."""
    seq_lp, _ = sequence_logprobs_and_nll(model, x, y)
    return seq_lp


def dpo_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the DPO binary preference loss plus reward margin and accuracy."""
    chosen_rewards = beta * (policy_chosen_lp - ref_chosen_lp)
    rejected_rewards = beta * (policy_rejected_lp - ref_rejected_lp)
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    metrics = {
        "reward_margin": float(logits.mean().item()),
        "accuracy": float((logits > 0).float().mean().item()),
    }
    return loss, metrics


def get_dpo_batch(
    split_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a random batch of (chosen_x, chosen_y, rejected_x, rejected_y)."""
    cx, cy, rx, ry = split_tensors
    ix = torch.randint(0, cx.size(0), (batch_size,))
    return cx[ix].to(device), cy[ix].to(device), rx[ix].to(device), ry[ix].to(device)


@torch.no_grad()
def estimate_dpo_loss(
    policy_model: BaseLanguageModel,
    ref_model: BaseLanguageModel,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    beta: float,
    device: str,
) -> dict[str, dict[str, float]]:
    """Deterministically evaluate DPO loss, NLL on chosen, margin, and accuracy on full splits."""
    policy_model.eval()
    ref_model.eval()
    results: dict[str, dict[str, float]] = {}

    for split_name, (cx, cy, rx, ry) in splits.items():
        cx_d, cy_d, rx_d, ry_d = cx.to(device), cy.to(device), rx.to(device), ry.to(device)
        p_c, nll_c = sequence_logprobs_and_nll(policy_model, cx_d, cy_d)
        p_r = sequence_logprobs(policy_model, rx_d, ry_d)
        r_c = sequence_logprobs(ref_model, cx_d, cy_d)
        r_r = sequence_logprobs(ref_model, rx_d, ry_d)
        loss, stats = dpo_loss(p_c, p_r, r_c, r_r, beta=beta)
        results[split_name] = {
            "loss": float(loss.item()),
            "nll": float(nll_c.item()),
            "margin": stats["reward_margin"],
            "acc": stats["accuracy"],
        }

    policy_model.train()
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Step 8: Alignment with DPO + NLL anchor")
    parser.add_argument("--sft", type=Path, default=Path("checkpoints/step7_sft_assistant.pt"))
    parser.add_argument("--dpo-data", type=Path, default=Path("data/dpo_prefs.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/step8_dpo_assistant.pt"))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--sft-weight", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(
        f"Loading SFT checkpoint: {args.sft} | Device: {device} | "
        f"beta: {args.beta} | sft_weight: {args.sft_weight}"
    )

    policy_model, tokenizer, meta = load_checkpoint(args.sft, device=device)
    ref_model, _, _ = load_checkpoint(args.sft, device=device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    block_size = getattr(policy_model, "block_size", None) or meta["config"]["block_size"]
    triples = ensure_dpo_dataset(args.dpo_data)

    c_xs, c_ys, r_xs, r_ys = [], [], [], []
    for item in triples:
        c_msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": item["chosen"]},
        ]
        r_msgs = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "content": item["rejected"]},
        ]
        cx, cy = encode_sft_example(c_msgs, tokenizer, block_size=block_size)
        rx, ry = encode_sft_example(r_msgs, tokenizer, block_size=block_size)
        if any(t != IGNORE_INDEX for t in cy) and any(t != IGNORE_INDEX for t in ry):
            c_xs.append(cx)
            c_ys.append(cy)
            r_xs.append(rx)
            r_ys.append(ry)

    perm = torch.randperm(len(c_xs))
    all_cx = torch.tensor(c_xs, dtype=torch.long)[perm]
    all_cy = torch.tensor(c_ys, dtype=torch.long)[perm]
    all_rx = torch.tensor(r_xs, dtype=torch.long)[perm]
    all_ry = torch.tensor(r_ys, dtype=torch.long)[perm]

    n_train = max(1, min(int(0.85 * len(c_xs)), len(c_xs) - 4))
    splits = {
        "train": (all_cx[:n_train], all_cy[:n_train], all_rx[:n_train], all_ry[:n_train]),
        "val": (all_cx[n_train:], all_cy[n_train:], all_rx[n_train:], all_ry[n_train:]),
    }
    print(
        f"DPO pairs: {len(c_xs)} (train {n_train}, val {len(c_xs) - n_train}) | "
        f"block_size {block_size}"
    )

    init_stats = estimate_dpo_loss(policy_model, ref_model, splits, args.beta, device)
    print(
        f"step 0 (ref=policy): train dpo {init_stats['train']['loss']:.4f}, "
        f"val dpo {init_stats['val']['loss']:.4f} | val nll {init_stats['val']['nll']:.4f} | "
        f"margin {init_stats['val']['margin']:+.4f} | acc {init_stats['val']['acc']:.2%}"
    )

    optimizer = torch.optim.AdamW(
        policy_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    t_start = time.time()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_stats: dict[str, dict[str, float]] | None = None
    best_step = 0

    policy_model.train()
    for step in range(1, args.steps + 1):
        lr = get_lr(step - 1, args.steps, args.lr, args.min_lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        cx, cy, rx, ry = get_dpo_batch(splits["train"], args.batch_size, device)
        p_c, nll_c = sequence_logprobs_and_nll(policy_model, cx, cy)
        p_r = sequence_logprobs(policy_model, rx, ry)
        with torch.no_grad():
            r_c = sequence_logprobs(ref_model, cx, cy)
            r_r = sequence_logprobs(ref_model, rx, ry)

        dpo_l, _ = dpo_loss(p_c, p_r, r_c, r_r, beta=args.beta)
        total_loss = dpo_l + args.sft_weight * nll_c

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.steps:
            stats = estimate_dpo_loss(policy_model, ref_model, splits, args.beta, device)
            if stats["val"]["loss"] < best_val_loss:
                best_val_loss = stats["val"]["loss"]
                best_state = {
                    k: v.detach().cpu().clone() for k, v in policy_model.state_dict().items()
                }
                best_stats = stats
                best_step = step
            print(
                f"step {step:4d}: train dpo {stats['train']['loss']:.4f}, "
                f"val dpo {stats['val']['loss']:.4f} | val nll {stats['val']['nll']:.4f} | "
                f"val margin {stats['val']['margin']:+.3f} | "
                f"val acc {stats['val']['acc']:.2%} | lr {lr:.6f} | "
                f"{time.time() - t_start:.1f}s"
            )

    if best_state is not None and best_stats is not None:
        policy_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        final_stats = best_stats
        print(
            f"Restored best val checkpoint from step {best_step} "
            f"(val dpo {final_stats['val']['loss']:.4f}, val acc {final_stats['val']['acc']:.2%})"
        )
    else:
        final_stats = estimate_dpo_loss(policy_model, ref_model, splits, args.beta, device)
        best_step = args.steps

    save_checkpoint(
        args.out,
        policy_model,
        tokenizer,
        model_type=meta["model_type"],
        config=meta["config"],
        step_name="Step 8: DPO Assistant",
        metrics={
            "stage": "dpo",
            "chat_mode": True,
            "dpo_beta": args.beta,
            "sft_weight": args.sft_weight,
            "sft_checkpoint": str(args.sft),
            "dataset": "dpo_prefs",
            "train_loss": round(final_stats["train"]["loss"], 4),
            "val_loss": round(final_stats["val"]["loss"], 4),
            "val_nll": round(final_stats["val"]["nll"], 4),
            "val_acc": round(final_stats["val"]["acc"], 4),
            "reward_margin": round(final_stats["val"]["margin"], 4),
            "best_step": best_step,
            "steps": args.steps,
            "device": device,
            "tokenizer_type": meta.get("tokenizer_type", "bpe"),
        },
    )

    policy_model.eval()
    sft_model, _, _ = load_checkpoint(args.sft, device=device)
    base_path = Path(
        meta.get("metrics", {}).get("base_checkpoint", "checkpoints/step6_tinystories_base.pt")
    )
    base_model = load_checkpoint(base_path, device=device)[0] if base_path.exists() else None

    print("\n--- Base vs. SFT vs. DPO Comparison (temp=0.2) ---")
    test_prompts = (
        "What is a rainbow?",
        "What is a ball?",
        "How many legs does a bird have?",
        "Hello!",
    )
    eos_id = tokenizer.special_tokens["<|eos|>"]
    for prompt in test_prompts:
        print(f"User: {prompt}")
        if base_model is not None:
            b_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            b_out = tokenizer.decode(
                list(base_model.generate_stream(b_ids, max_new_tokens=25, temperature=0.2, top_k=10))
            ).strip()
            print(f"  Base: {b_out}")

        p_str = format_conversation(
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            add_generation_prompt=True,
        )
        p_ids = torch.tensor(
            [tokenizer.encode(p_str, allow_special=True)], dtype=torch.long, device=device
        )
        sft_out = tokenizer.decode(
            list(
                sft_model.generate_stream(
                    p_ids, max_new_tokens=40, temperature=0.2, top_k=10, eos_token_id=eos_id
                )
            )
        ).strip()
        dpo_out = tokenizer.decode(
            list(
                policy_model.generate_stream(
                    p_ids, max_new_tokens=40, temperature=0.2, top_k=10, eos_token_id=eos_id
                )
            )
        ).strip()
        print(f"  SFT : {sft_out}")
        print(f"  DPO : {dpo_out}")


if __name__ == "__main__":
    main()
