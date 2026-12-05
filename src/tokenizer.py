"""Character-level CTC tokenizer with [BLANK], space, apostrophe, and a-z."""

from __future__ import annotations

import re
from typing import Dict, List


class CharTokenizer:
    """Simple character-level tokenizer for CTC-based Speech-to-Text.

    Vocabulary (29 tokens):
        0: [BLANK]  (CTC blank token, strictly required at index 0)
        1: ' '      (word boundary space)
        2: "'"      (apostrophe)
        3..28: 'a'..'z'
    """

    BLANK_TOKEN: str = "[BLANK]"
    BLANK_ID: int = 0

    def __init__(self) -> None:
        chars: List[str] = [" ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        self.id_to_token: Dict[int, str] = {self.BLANK_ID: self.BLANK_TOKEN}
        for idx, ch in enumerate(chars, start=1):
            self.id_to_token[idx] = ch

        self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in self.id_to_token.items()}
        self.vocab_size: int = len(self.id_to_token)  # 29

    @staticmethod
    def normalize_text(text: str) -> str:
        """Lowercase and filter text to allowed characters: a-z, space, apostrophe."""
        cleaned = text.lower()
        cleaned = re.sub(r"[^a-z' ]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def encode(self, text: str) -> List[int]:
        """Convert normalized transcript string into token IDs (excluding [BLANK])."""
        normalized = self.normalize_text(text)
        return [self.token_to_id[ch] for ch in normalized if ch in self.token_to_id]

    def decode_ids(self, ids: List[int], skip_blank: bool = True) -> str:
        """Convert a list of token IDs back into a string."""
        out: List[str] = []
        for idx in ids:
            if idx == self.BLANK_ID:
                if not skip_blank:
                    out.append(self.BLANK_TOKEN)
            elif idx in self.id_to_token:
                out.append(self.id_to_token[idx])
        return "".join(out)

    def get_vocab(self) -> List[str]:
        """Return ordered vocabulary list indexed by token ID."""
        return [self.id_to_token[i] for i in range(self.vocab_size)]
