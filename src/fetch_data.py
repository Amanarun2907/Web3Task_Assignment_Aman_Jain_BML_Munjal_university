"""Fetch a 16-sample 16kHz subset from LibriSpeech dev-clean for the CTC overfit test."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import requests
import soundfile as sf
import torch
import torchaudio

from src.tokenizer import CharTokenizer

LIBRISPEECH_PARQUET_URL = (
    "https://huggingface.co/api/datasets/hf-internal-testing/"
    "librispeech_asr_dummy/parquet/clean/validation/0.parquet"
)


def fetch_librispeech_subset(
    output_dir: str | Path = "data/samples",
    num_samples: int = 16,
    min_duration_sec: float = 1.8,
    max_duration_sec: float = 6.5,
) -> List[Dict[str, Any]]:
    """Download LibriSpeech dev-clean dummy parquet and export `num_samples` 16kHz WAV clips."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Fetching LibriSpeech dev-clean parquet from {LIBRISPEECH_PARQUET_URL}...")
    resp = requests.get(LIBRISPEECH_PARQUET_URL, timeout=60)
    resp.raise_for_status()

    table = pq.read_table(io.BytesIO(resp.content))
    df = table.to_pandas()

    tokenizer = CharTokenizer()
    manifest: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        if len(manifest) >= num_samples:
            break

        audio_info = row["audio"]
        audio_bytes = audio_info["bytes"]
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        duration = len(mono) / float(sr)

        if duration < min_duration_sec or duration > max_duration_sec:
            continue

        raw_text = str(row["text"])
        clean_text = tokenizer.normalize_text(raw_text)
        if len(clean_text) < 10:
            continue

        # Resample to 16kHz if needed
        waveform = torch.from_numpy(mono).unsqueeze(0)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=16000)
            sr = 16000

        utt_id = str(row["id"])
        filename = f"{utt_id}.wav"
        wav_path = out_path / filename
        sf.write(str(wav_path), waveform.squeeze(0).numpy(), sr, subtype="PCM_16")

        manifest.append(
            {
                "id": utt_id,
                "filename": filename,
                "speaker_id": str(row.get("speaker_id", utt_id.split("-")[0])),
                "chapter_id": str(row.get("chapter_id", utt_id.split("-")[1] if "-" in utt_id else "0")),
                "sample_rate": sr,
                "duration_sec": round(waveform.size(1) / float(sr), 3),
                "raw_transcript": raw_text,
                "transcript": clean_text,
            }
        )

    manifest_file = out_path / "manifest.json"
    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved {len(manifest)} LibriSpeech dev-clean 16kHz WAV samples to {out_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch 16 LibriSpeech dev-clean samples.")
    parser.add_argument("--output-dir", default="data/samples")
    parser.add_argument("--num-samples", type=int, default=16)
    args = parser.parse_args()
    fetch_librispeech_subset(output_dir=args.output_dir, num_samples=args.num_samples)
