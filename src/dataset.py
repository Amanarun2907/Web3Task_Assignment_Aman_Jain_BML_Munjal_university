"""Dataset and CTC collate function for variable-length speech sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.features import MelSpectrogramExtractor
from src.tokenizer import CharTokenizer


class OverfitSpeechDataset(Dataset):
    """Loads the 10-20 sample audio subset and extracts Log-Mel + token targets."""

    def __init__(
        self,
        manifest_path: str | Path,
        feature_extractor: MelSpectrogramExtractor,
        tokenizer: CharTokenizer,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        self.feature_extractor = feature_extractor
        self.tokenizer = tokenizer

        with self.manifest_path.open("r", encoding="utf-8") as f:
            self.records: List[Dict[str, Any]] = json.load(f)

        self.cached_items: List[Dict[str, Any]] = []
        for rec in self.records:
            audio_path = self.root_dir / rec["filename"]
            mel, duration = self.feature_extractor.extract_from_file(audio_path)
            transcript = self.tokenizer.normalize_text(rec["transcript"])
            target_ids = torch.tensor(self.tokenizer.encode(transcript), dtype=torch.long)

            self.cached_items.append(
                {
                    "id": rec["id"],
                    "filename": rec["filename"],
                    "speaker_id": rec.get("speaker_id", "unknown"),
                    "chapter_id": rec.get("chapter_id", "unknown"),
                    "duration_sec": round(duration, 3),
                    "transcript": transcript,
                    "mel": mel,  # shape: [time_i, n_mels]
                    "target_ids": target_ids,  # shape: [target_len_i]
                }
            )

    def __len__(self) -> int:
        return len(self.cached_items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.cached_items[idx]


def ctc_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length spectrograms and flatten CTC targets.

    Returns dict with:
        mel_specs:      # shape: [batch, max_time_in, n_mels]
        input_lengths:  # shape: [batch] (unpadded mel frame counts)
        targets_flat:   # shape: [sum(target_lengths)] (1D concatenated targets for CTCLoss)
        target_lengths: # shape: [batch]
        transcripts:    List[str] of length batch
        ids:            List[str] of length batch
    """
    mel_list = [item["mel"] for item in batch]  # each [time_i, n_mels]
    target_list = [item["target_ids"] for item in batch]  # each [target_len_i]

    input_lengths = torch.tensor([m.size(0) for m in mel_list], dtype=torch.long)  # shape: [batch]
    target_lengths = torch.tensor([t.size(0) for t in target_list], dtype=torch.long)  # shape: [batch]

    # Pad variable-length Mel spectrograms along time dimension (dim=0) -> [batch, max_time_in, n_mels]
    mel_specs = pad_sequence(mel_list, batch_first=True, padding_value=0.0)

    # Flatten target sequences into 1D vector -> [sum(target_lengths)]
    targets_flat = torch.cat(target_list, dim=0)

    return {
        "mel_specs": mel_specs,
        "input_lengths": input_lengths,
        "targets_flat": targets_flat,
        "target_lengths": target_lengths,
        "transcripts": [item["transcript"] for item in batch],
        "ids": [item["id"] for item in batch],
    }
