"""Audio loading and Log-Mel spectrogram feature extraction (16kHz)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio


class MelSpectrogramExtractor:
    """Convert raw 16kHz waveforms into normalized Log-Mel spectrograms.

    Config:
        sample_rate: 16000 Hz
        n_fft: 400 (25 ms window)
        hop_length: 160 (10 ms frame step -> 100 frames/sec)
        n_mels: 80 Mel filterbank bins
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            f_min=0.0,
            f_max=float(sample_rate // 2),
            n_mels=n_mels,
            power=2.0,
        )

    def load_audio(self, source: str | Path | bytes) -> Tuple[torch.Tensor, int]:
        """Load audio from path or raw bytes into mono float32 waveform [1, num_samples]."""
        if isinstance(source, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(str(source), dtype="float32", always_2d=True)

        # Mix down to mono -> shape: [1, num_samples]
        mono = data.mean(axis=1)
        waveform = torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=self.sample_rate)

        return waveform, self.sample_rate

    def extract_from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Compute per-utterance normalized Log-Mel spectrogram.

        Args:
            waveform: Mono audio tensor, shape: [1, num_samples]
        Returns:
            log_mel: Normalized spectrogram, shape: [time_frames, n_mels]
        """
        # MelSpectrogram output -> shape: [1, n_mels, time_frames]
        mel = self.mel_transform(waveform)
        log_mel = torch.log(mel.clamp(min=1e-6))

        # Per-utterance zero-mean, unit-variance normalization
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True).clamp(min=1e-5)
        norm_mel = (log_mel - mean) / std

        # Squeeze channel and transpose -> shape: [time_frames, n_mels]
        return norm_mel.squeeze(0).transpose(0, 1).contiguous()

    def extract_from_file(self, source: str | Path | bytes) -> Tuple[torch.Tensor, float]:
        """Load audio and return (log_mel [time_frames, n_mels], duration_seconds)."""
        waveform, sr = self.load_audio(source)
        duration = waveform.size(1) / float(sr)
        features = self.extract_from_waveform(waveform)
        return features, duration
