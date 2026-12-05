"""Custom PyTorch Speech-to-Text model with 1D-CNN temporal downsampling and Bi-GRU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for EdgeCTCSpeechModel (compact edge-optimized footprint)."""

    n_mels: int = 80
    vocab_size: int = 29
    conv_channels_1: int = 96
    conv_channels_2: int = 160
    rnn_hidden_size: int = 160
    rnn_layers: int = 2
    dropout: float = 0.05


def conv1d_output_length(
    input_lengths: torch.Tensor,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int = 1,
) -> torch.Tensor:
    """Exact PyTorch Conv1d output length formula for a 1D tensor of lengths.

    Formula:
        L_out = floor((L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    """
    numerator = input_lengths + 2 * padding - dilation * (kernel_size - 1) - 1
    return torch.div(numerator, stride, rounding_mode="floor") + 1


class EdgeCTCSpeechModel(nn.Module):
    """Edge-optimized Speech-to-Text model built from scratch in PyTorch.

    Architecture progression:
        1. 1D-CNN Frontend: Downsamples time dimension by 4x (two stride-2 Conv1d layers)
           plus a stride-1 acoustic context Conv1d layer. Reduces 10ms mel frames to
           40ms acoustic frames for memory-efficient recurrent sequence modeling and
           well-conditioned CTC alignment lengths.
        2. Bidirectional GRU Stack: 3-layer Bi-GRU with packed sequence handling so
           right-padding frames never corrupt backward hidden states.
        3. Linear CTC Projection: Maps hidden states to per-frame vocabulary logits
           (29 classes: [BLANK], space, apostrophe, a-z).
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()

        # Store conv layer specs so input_lengths propagation is exact and verifiable
        self.conv_specs = [
            {"kernel_size": 5, "stride": 2, "padding": 2},
            {"kernel_size": 5, "stride": 2, "padding": 2},
            {"kernel_size": 3, "stride": 1, "padding": 1},
        ]
        self.downsample_factor: int = 4

        self.conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=self.config.n_mels,
                out_channels=self.config.conv_channels_1,
                kernel_size=5,
                stride=2,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(self.config.conv_channels_1),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(
                in_channels=self.config.conv_channels_1,
                out_channels=self.config.conv_channels_2,
                kernel_size=5,
                stride=2,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(self.config.conv_channels_2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(
                in_channels=self.config.conv_channels_2,
                out_channels=self.config.conv_channels_2,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm1d(self.config.conv_channels_2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
        )

        self.rnn = nn.GRU(
            input_size=self.config.conv_channels_2,
            hidden_size=self.config.rnn_hidden_size,
            num_layers=self.config.rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.config.dropout if self.config.rnn_layers > 1 else 0.0,
        )

        rnn_out_dim = self.config.rnn_hidden_size * 2  # bidirectional -> 512
        self.post_norm = nn.LayerNorm(rnn_out_dim)
        self.classifier = nn.Linear(rnn_out_dim, self.config.vocab_size)

    def compute_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute exact valid time lengths after the 1D-CNN temporal downsampler.

        Args:
            input_lengths: Tensor of unpadded mel-frame lengths, shape: [batch]
        Returns:
            output_lengths: Tensor of valid downsampled lengths, shape: [batch]
        """
        lengths = input_lengths.clone()
        for spec in self.conv_specs:
            lengths = conv1d_output_length(
                lengths,
                kernel_size=spec["kernel_size"],
                stride=spec["stride"],
                padding=spec["padding"],
            )
        return lengths.clamp(min=1)

    def forward(
        self,
        mel_specs: torch.Tensor,
        input_lengths: torch.Tensor,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, Dict[str, list]]:
        """Forward pass from padded Mel-spectrograms to CTC logits.

        Args:
            mel_specs: Padded log-mel spectrograms, shape: [batch, time_in, n_mels]
            input_lengths: Valid mel frame counts before padding, shape: [batch]
            return_trace: If True, also return observed intermediate tensor shapes.

        Returns:
            logits: Raw unnormalized frame logits, shape: [batch, time_out, vocab_size]
            output_lengths: Valid frame lengths for CTCLoss, shape: [batch]
        """
        # Conv1d expects channel-first layout: [batch, n_mels, time_in]
        x = mel_specs.transpose(1, 2)  # shape: [batch, n_mels, time_in]

        x = self.conv1(x)  # shape: [batch, 128, time_in // 2]
        conv1_shape = list(x.shape)

        x = self.conv2(x)  # shape: [batch, 256, time_in // 4]
        conv2_shape = list(x.shape)

        x = self.conv3(x)  # shape: [batch, 256, time_in // 4]
        conv3_shape = list(x.shape)

        # Compute exact valid lengths after 4x temporal downsampling -> shape: [batch]
        output_lengths = self.compute_output_lengths(input_lengths)

        # Transpose back to sequence-first inside batch: [batch, time_out, 256]
        x = x.transpose(1, 2)  # shape: [batch, time_out, 256]
        max_time = x.size(1)

        # Pack padded sequences so Bi-GRU backward pass ignores trailing padding
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            output_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.rnn(packed)
        rnn_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_time,
        )  # shape: [batch, time_out, 512]

        rnn_out = self.post_norm(rnn_out)  # shape: [batch, time_out, 512]
        logits = self.classifier(rnn_out)  # shape: [batch, time_out, vocab_size]

        if return_trace:
            trace = {
                "mel_input": list(mel_specs.shape),
                "conv1_out": conv1_shape,
                "conv2_out": conv2_shape,
                "conv3_out": conv3_shape,
                "rnn_out": list(rnn_out.shape),
                "logits": list(logits.shape),
                "log_probs_ctc": [logits.size(1), logits.size(0), logits.size(2)],
            }
            return logits, output_lengths, trace

        return logits, output_lengths

    def forward_log_probs(
        self,
        mel_specs: torch.Tensor,
        input_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience forward returning CTC-ready log-probabilities [time_out, batch, vocab_size]."""
        logits, output_lengths = self.forward(mel_specs, input_lengths)
        # CTCLoss requires log_softmax along class dim and [T, N, C] layout
        log_probs = F.log_softmax(logits, dim=-1)  # shape: [batch, time_out, vocab_size]
        log_probs_ctc = log_probs.transpose(0, 1)  # shape: [time_out, batch, vocab_size]
        return log_probs_ctc, output_lengths

    def count_parameters(self) -> Dict[str, int]:
        """Return trainable parameter counts by module."""
        conv_params = (
            sum(p.numel() for p in self.conv1.parameters())
            + sum(p.numel() for p in self.conv2.parameters())
            + sum(p.numel() for p in self.conv3.parameters())
        )
        rnn_params = sum(p.numel() for p in self.rnn.parameters())
        head_params = sum(p.numel() for p in self.post_norm.parameters()) + sum(
            p.numel() for p in self.classifier.parameters()
        )
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "conv_frontend": conv_params,
            "bi_gru_encoder": rnn_params,
            "ctc_head": head_params,
            "total": total,
        }
