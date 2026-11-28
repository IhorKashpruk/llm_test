"""Character-level tokenizer for Step 1 of the Mini-LLM project."""

from __future__ import annotations


class CharTokenizer:
    """Maps individual characters to integer token IDs and back."""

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
