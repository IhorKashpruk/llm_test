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
