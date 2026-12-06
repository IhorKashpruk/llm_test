"""Chat prompt formatting and assistant-only loss masking for Step 7 (SFT)."""

from __future__ import annotations

IGNORE_INDEX = -100
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def format_conversation(
    messages: list[dict[str, str]], add_generation_prompt: bool = False
) -> str:
    """Format role-tagged messages using <|system|>, <|user|>, <|assistant|>, <|eos|>."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role: {role}")
        parts.append(f"<|{role}|>{content}")
        if role == "assistant":
            parts.append("<|eos|>")

    if add_generation_prompt:
        parts.append("<|assistant|>")

    return "".join(parts)


def encode_sft_example(
    messages: list[dict[str, str]],
    tokenizer: object,
    block_size: int,
) -> tuple[list[int], list[int]]:
    """Encode a conversation into (x, y) where loss is masked on non-assistant tokens."""
    specials = getattr(tokenizer, "special_tokens", None)
    if not specials:
        raise ValueError("SFT requires a tokenizer with special chat tokens (BPETokenizer)")

    eos_id = specials["<|eos|>"]
    tokens: list[int] = []
    loss_mask: list[bool] = []

    for msg in messages:
        role = msg["role"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role: {role}")

        header_id = specials[f"<|{role}|>"]
        tokens.append(header_id)
        loss_mask.append(False)

        content_ids = tokenizer.encode(msg["content"], allow_special=False)
        tokens.extend(content_ids)
        loss_mask.extend([role == "assistant"] * len(content_ids))

        if role == "assistant":
            tokens.append(eos_id)
            loss_mask.append(True)

    x = tokens[:-1][:block_size]
    y = [
        tok if mask else IGNORE_INDEX
        for tok, mask in zip(tokens[1:], loss_mask[1:])
    ][:block_size]

    pad_len = block_size - len(x)
    if pad_len > 0:
        x.extend([eos_id] * pad_len)
        y.extend([IGNORE_INDEX] * pad_len)

    return x, y


def build_chat_prompt_ids(
    messages: list[dict[str, str]],
    system_prompt: str,
    tokenizer: object,
    block_size: int,
    chat_template: str = "mini",
) -> tuple[list[int], dict[str, int]]:
    """Build prompt IDs for multi-turn chat, dropping oldest turns to fit block_size."""
    if chat_template == "chatml":
        return _build_chatml_prompt_ids(messages, system_prompt, tokenizer, block_size)

    specials = getattr(tokenizer, "special_tokens", None)
    if not specials:
        raise ValueError("Multi-turn chat requires a tokenizer with special chat tokens")

    sys_header = specials["<|system|>"]
    assistant_header = specials["<|assistant|>"]
    eos_id = specials["<|eos|>"]

    clean_sys = system_prompt.strip()
    sys_ids = (
        [sys_header] + tokenizer.encode(clean_sys, allow_special=False) if clean_sys else []
    )

    conv_turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not conv_turns:
        prompt_ids = (sys_ids + [assistant_header])[-block_size:]
        return prompt_ids, {
            "prompt_tokens": len(prompt_ids),
            "block_size": block_size,
            "turns_kept": 0,
            "turns_dropped": 0,
        }

    encoded_turns: list[list[int]] = []
    for msg in conv_turns:
        role = msg["role"]
        toks = [specials[f"<|{role}|>"]] + tokenizer.encode(
            msg.get("content", ""), allow_special=False
        )
        if role == "assistant":
            toks.append(eos_id)
        encoded_turns.append(toks)

    latest = encoded_turns[-1]
    if len(sys_ids) + len(latest) + 1 > block_size:
        avail_for_latest = block_size - len(sys_ids) - 1
        if avail_for_latest > 0:
            prompt_ids = sys_ids + latest[-avail_for_latest:] + [assistant_header]
        else:
            prompt_ids = (latest + [assistant_header])[-(block_size - 1) :]
            if len(prompt_ids) < block_size and prompt_ids[-1] != assistant_header:
                prompt_ids.append(assistant_header)
            if prompt_ids[-1] != assistant_header:
                prompt_ids = prompt_ids[-(block_size - 1) :] + [assistant_header]
        turns_kept = 1
        turns_dropped = len(encoded_turns) - 1
    else:
        selected = [latest]
        used = len(sys_ids) + len(latest) + 1
        for turn_ids in reversed(encoded_turns[:-1]):
            if used + len(turn_ids) <= block_size:
                selected.append(turn_ids)
                used += len(turn_ids)
            else:
                break
        selected.reverse()
        prompt_ids = sys_ids + [tid for t in selected for tid in t] + [assistant_header]
        turns_kept = len(selected)
        turns_dropped = len(encoded_turns) - turns_kept

    return prompt_ids, {
        "prompt_tokens": len(prompt_ids),
        "block_size": block_size,
        "turns_kept": turns_kept,
        "turns_dropped": turns_dropped,
    }


def _build_chatml_prompt_ids(
    messages: list[dict[str, str]],
    system_prompt: str,
    tokenizer: object,
    block_size: int,
) -> tuple[list[int], dict[str, int]]:
    """Build ChatML prompt IDs (<|im_start|>role\\n...<|im_end|>\\n) within block_size."""
    clean_sys = system_prompt.strip()
    sys_ids = (
        tokenizer.encode(f"<|im_start|>system\n{clean_sys}<|im_end|>\n", allow_special=True)
        if clean_sys
        else []
    )
    gen_header_ids = tokenizer.encode("<|im_start|>assistant\n", allow_special=True)

    conv_turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not conv_turns:
        prompt_ids = (sys_ids + gen_header_ids)[-block_size:]
        return prompt_ids, {
            "prompt_tokens": len(prompt_ids),
            "block_size": block_size,
            "turns_kept": 0,
            "turns_dropped": 0,
        }

    encoded_turns = [
        tokenizer.encode(
            f"<|im_start|>{msg['role']}\n{msg.get('content', '')}<|im_end|>\n",
            allow_special=True,
        )
        for msg in conv_turns
    ]

    latest = encoded_turns[-1]
    if len(sys_ids) + len(latest) + len(gen_header_ids) > block_size:
        avail_for_latest = block_size - len(sys_ids) - len(gen_header_ids)
        if avail_for_latest > 0:
            prompt_ids = sys_ids + latest[-avail_for_latest:] + gen_header_ids
        else:
            tail_budget = max(0, block_size - len(gen_header_ids))
            prompt_ids = (latest[-tail_budget:] if tail_budget > 0 else []) + gen_header_ids
            prompt_ids = prompt_ids[-block_size:]
        turns_kept = 1
        turns_dropped = len(encoded_turns) - 1
    else:
        selected = [latest]
        used = len(sys_ids) + len(latest) + len(gen_header_ids)
        for turn_ids in reversed(encoded_turns[:-1]):
            if used + len(turn_ids) <= block_size:
                selected.append(turn_ids)
                used += len(turn_ids)
            else:
                break
        selected.reverse()
        prompt_ids = sys_ids + [tid for t in selected for tid in t] + gen_header_ids
        turns_kept = len(selected)
        turns_dropped = len(encoded_turns) - turns_kept

    return prompt_ids, {
        "prompt_tokens": len(prompt_ids),
        "block_size": block_size,
        "turns_kept": turns_kept,
        "turns_dropped": turns_dropped,
    }
