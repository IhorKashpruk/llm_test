"""Character-level (Step 1) and byte-level BPE (Step 4) tokenizers."""

from __future__ import annotations

from collections import Counter
import re

DEFAULT_SPECIAL_TOKENS = ["<|system|>", "<|user|>", "<|assistant|>", "<|eos|>"]
BPE_SPLIT_PATTERN = r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+"


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of pair in ids with new_id."""
    merged: list[int] = []
    i = 0
    n = len(ids)
    p0, p1 = pair
    while i < n:
        if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class CharTokenizer:
    """Step 1: Maps individual characters to integer token IDs and back."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = list(chars)
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a vocabulary from the sorted unique characters in text."""
        chars = sorted(set(text))
        return cls(chars)

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs, skipping characters outside the vocabulary."""
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back into text."""
        return "".join(self.itos[i] for i in ids if i in self.itos)

    def state_dict(self) -> dict:
        """Serialize vocabulary so checkpoints are self-contained."""
        return {"type": "char", "chars": self.chars}

    @classmethod
    def from_state_dict(cls, state: dict) -> CharTokenizer:
        """Restore a CharTokenizer from a saved checkpoint state."""
        return cls(state["chars"])


class BPETokenizer:
    """Step 4: Byte-level Byte-Pair Encoding tokenizer with special chat tokens."""

    def __init__(
        self,
        merges: list[tuple[int, int]] | list[list[int]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.merge_ranks: dict[tuple[int, int], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for rank, (p0, p1) in enumerate(self.merges):
            self.vocab[256 + rank] = self.vocab[p0] + self.vocab[p1]

        specials = DEFAULT_SPECIAL_TOKENS if special_tokens is None else list(special_tokens)
        base_special_id = 256 + len(self.merges)
        self.special_tokens: dict[str, int] = {
            tok: base_special_id + i for i, tok in enumerate(specials)
        }
        self.inverse_special_tokens: dict[int, str] = {
            idx: tok for tok, idx in self.special_tokens.items()
        }
        self.vocab_size = 256 + len(self.merges) + len(self.special_tokens)

        self._split_re = re.compile(BPE_SPLIT_PATTERN)
        if self.special_tokens:
            pattern = "(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")"
            self._special_re: re.Pattern[str] | None = re.compile(pattern)
        else:
            self._special_re = None

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 512,
        special_tokens: list[str] | None = None,
    ) -> BPETokenizer:
        """Train BPE merge rules from raw text up to target vocab_size."""
        specials = DEFAULT_SPECIAL_TOKENS if special_tokens is None else list(special_tokens)
        min_vocab = 256 + len(specials)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be at least 256 + {len(specials)} special tokens = {min_vocab}"
            )

        num_merges = vocab_size - min_vocab
        chunk_counts = Counter(re.findall(BPE_SPLIT_PATTERN, text))
        work_chunks: list[tuple[list[int], int]] = [
            (list(chunk.encode("utf-8")), count) for chunk, count in chunk_counts.items()
        ]

        merges: list[tuple[int, int]] = []
        for i in range(num_merges):
            stats: dict[tuple[int, int], int] = {}
            for ids, count in work_chunks:
                if len(ids) < 2:
                    continue
                for p0, p1 in zip(ids, ids[1:]):
                    pair = (p0, p1)
                    stats[pair] = stats.get(pair, 0) + count

            if not stats:
                break

            best_pair = max(stats, key=stats.__getitem__)
            new_id = 256 + i
            merges.append(best_pair)
            work_chunks = [
                (_merge_pair(ids, best_pair, new_id), count) for ids, count in work_chunks
            ]

        return cls(merges=merges, special_tokens=specials)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = float("inf")
            for pair in zip(ids, ids[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, 256 + int(best_rank))
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode arbitrary UTF-8 text into BPE token IDs."""
        if not text:
            return []

        parts = (
            self._special_re.split(text)
            if (allow_special and self._special_re is not None)
            else [text]
        )
        chunk_cache: dict[str, list[int]] = {}
        ids: list[int] = []

        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_tokens:
                ids.append(self.special_tokens[part])
                continue
            for chunk in self._split_re.findall(part):
                cached = chunk_cache.get(chunk)
                if cached is None:
                    cached = self._encode_chunk(chunk.encode("utf-8"))
                    chunk_cache[chunk] = cached
                ids.extend(cached)

        return ids

    def token_bytes(self, token_id: int) -> bytes:
        """Return the raw UTF-8 bytes corresponding to token_id."""
        if token_id in self.vocab:
            return self.vocab[token_id]
        if token_id in self.inverse_special_tokens:
            return self.inverse_special_tokens[token_id].encode("utf-8")
        return b""

    def decode(self, ids: list[int]) -> str:
        """Decode BPE token IDs back to text."""
        raw = b"".join(self.token_bytes(i) for i in ids)
        return raw.decode("utf-8", errors="replace")

    def state_dict(self) -> dict:
        """Serialize BPE merges and special tokens for self-contained checkpoints."""
        return {
            "type": "bpe",
            "merges": [[a, b] for a, b in self.merges],
            "special_tokens": list(self.special_tokens.keys()),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> BPETokenizer:
        """Restore a BPETokenizer from a saved checkpoint state."""
        return cls(
            merges=state["merges"],
            special_tokens=state.get("special_tokens", DEFAULT_SPECIAL_TOKENS),
        )


class HFTokenizerWrapper:
    """Step 10: Thin wrapper around HuggingFace `tokenizers.Tokenizer` JSON for real checkpoints."""

    def __init__(self, tokenizer_json: str, eos_token: str = "<|im_end|>") -> None:
        from tokenizers import Tokenizer

        self.tokenizer_json = tokenizer_json
        self.eos_token = eos_token
        self._tok = Tokenizer.from_str(tokenizer_json)
        self.vocab_size = self._tok.get_vocab_size()

        vocab = self._tok.get_vocab()
        self.special_tokens: dict[str, int] = {}
        for tok in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", eos_token):
            if tok in vocab:
                self.special_tokens[tok] = vocab[tok]
        if eos_token in vocab:
            self.special_tokens["<|eos|>"] = vocab[eos_token]

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=False)

    def decode_piece(self, token_id: int) -> str:
        piece = self._tok.id_to_token(token_id)
        if piece is None:
            return ""
        # Convert common GPT-2/SmolLM byte-level space marker (Ġ) for readable inspectors.
        return piece.replace("Ġ", " ").replace("Ċ", "\n")

    def state_dict(self) -> dict:
        return {
            "type": "hf_json",
            "tokenizer_json": self.tokenizer_json,
            "eos_token": self.eos_token,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> HFTokenizerWrapper:
        return cls(
            tokenizer_json=state["tokenizer_json"],
            eos_token=state.get("eos_token", "<|im_end|>"),
        )


def load_tokenizer(state: dict) -> CharTokenizer | BPETokenizer | HFTokenizerWrapper:
    """Restore CharTokenizer, BPETokenizer, or HFTokenizerWrapper from checkpoint metadata."""
    tok_type = state.get("type", "char")
    if tok_type == "char":
        return CharTokenizer.from_state_dict(state)
    if tok_type == "bpe":
        return BPETokenizer.from_state_dict(state)
    if tok_type == "hf_json":
        return HFTokenizerWrapper.from_state_dict(state)
    raise ValueError(f"Unsupported tokenizer type: {tok_type}")
