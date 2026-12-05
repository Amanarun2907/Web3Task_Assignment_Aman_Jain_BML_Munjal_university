"""Greedy CTC decoder and evaluation metrics (CER / WER)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from src.tokenizer import CharTokenizer


@dataclass
class DecodedSample:
    """Detailed CTC greedy decoding output for inspection and visualization."""

    text: str
    raw_indices: List[int]
    raw_tokens: List[str]
    collapsed_tokens: List[str]


class GreedyCTCDecoder:
    """Greedy CTC decoder: argmax -> collapse consecutive repeats -> strip [BLANK]."""

    def __init__(self, tokenizer: CharTokenizer) -> None:
        self.tokenizer = tokenizer
        self.blank_id = tokenizer.BLANK_ID

    def decode_sequence(
        self,
        logits: torch.Tensor,
        valid_length: int | None = None,
    ) -> DecodedSample:
        """Decode a single utterance's logits.

        Args:
            logits: Tensor of shape [time, num_classes] (raw logits or log-probs).
            valid_length: Optional unpadded time length for this utterance.
        """
        if valid_length is not None:
            logits = logits[:valid_length]  # shape: [valid_time, num_classes]

        # Step 1: Argmax along vocabulary dimension -> shape: [valid_time]
        pred_ids: List[int] = torch.argmax(logits, dim=-1).tolist()

        # Map frame IDs to human-readable tokens for inspection
        raw_tokens: List[str] = [
            "_" if idx == self.blank_id else self.tokenizer.id_to_token[idx]
            for idx in pred_ids
        ]

        # Step 2: Collapse consecutive identical IDs BEFORE removing [BLANK].
        # Note: [a, a, BLANK, a] -> [a, BLANK, a] -> "aa" (preserves true doubles!)
        collapsed_ids: List[int] = []
        prev_id: int | None = None
        for idx in pred_ids:
            if idx != prev_id:
                collapsed_ids.append(idx)
                prev_id = idx

        collapsed_tokens: List[str] = [
            "_" if idx == self.blank_id else self.tokenizer.id_to_token[idx]
            for idx in collapsed_ids
        ]

        # Step 3: Remove CTC [BLANK] tokens and join characters
        final_ids: List[int] = [idx for idx in collapsed_ids if idx != self.blank_id]
        text: str = self.tokenizer.decode_ids(final_ids, skip_blank=True)

        return DecodedSample(
            text=text,
            raw_indices=pred_ids,
            raw_tokens=raw_tokens,
            collapsed_tokens=collapsed_tokens,
        )

    def decode_batch(
        self,
        logits: torch.Tensor,
        input_lengths: torch.Tensor | Sequence[int] | None = None,
    ) -> List[str]:
        """Greedy-decode a batch of logits.

        Args:
            logits: Tensor of shape [batch, time, num_classes].
            input_lengths: Optional valid time lengths per batch element, shape: [batch].
        """
        batch_size = logits.size(0)
        results: List[str] = []
        for b in range(batch_size):
            valid_len = int(input_lengths[b]) if input_lengths is not None else None
            results.append(self.decode_sequence(logits[b], valid_length=valid_len).text)
        return results


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    dp = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, len_b + 1):
            temp = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[len_b]


def compute_cer(prediction: str, reference: str) -> float:
    """Character Error Rate (edit distance / reference character count)."""
    if len(reference) == 0:
        return 0.0 if len(prediction) == 0 else 1.0
    return _levenshtein(list(prediction), list(reference)) / len(reference)


def compute_wer(prediction: str, reference: str) -> float:
    """Word Error Rate (word edit distance / reference word count)."""
    ref_words = reference.split()
    pred_words = prediction.split()
    if len(ref_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    return _levenshtein(pred_words, ref_words) / len(ref_words)


def evaluate_predictions(predictions: List[str], references: List[str]) -> Tuple[float, float, int]:
    """Compute dataset-level CER, WER, and exact-match count."""
    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    exact_matches = 0

    for pred, ref in zip(predictions, references):
        total_char_edits += _levenshtein(list(pred), list(ref))
        total_chars += max(len(ref), 1)
        pred_w = pred.split()
        ref_w = ref.split()
        total_word_edits += _levenshtein(pred_w, ref_w)
        total_words += max(len(ref_w), 1)
        if pred == ref:
            exact_matches += 1

    cer = total_char_edits / max(total_chars, 1)
    wer = total_word_edits / max(total_words, 1)
    return cer, wer, exact_matches
