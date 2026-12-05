"""Generate a clean, well-documented Jupyter Notebook for the Speech-to-Text CTC Overfit Task."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def create_notebook(output_path: str | Path = "notebooks/stt_ctc_overfit.ipynb") -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Edge-Optimized Speech-to-Text (STT) Pipeline from Scratch with PyTorch & CTC Loss

**Objective ("The Overfit Test"):** Build a custom Speech-to-Text architecture completely from scratch in PyTorch (zero pre-trained weights, zero high-level STT pipeline APIs) and successfully overfit a 16-sample subset of **LibriSpeech `dev-clean`** until CTC loss approaches zero and greedy decoding verbatim reproduces every transcript.

### Architecture & Constraints Checklist
- **No Pre-Trained Weights:** Initialized from scratch (`EdgeCTCSpeechModel`).
- **No High-Level STT APIs:** Uses raw `torch`, `torchaudio`, and `nn.CTCLoss` only.
- **16kHz Log-Mel Features:** `n_mels=80`, `n_fft=400` (25ms), `hop_length=160` (10ms).
- **Character Tokenizer:** `[BLANK]=0`, `' '`, `"'"`, `a-z` (29 classes).
- **4× Temporal Downsampling:** Two stride-2 `Conv1d` layers reduce 100 Hz Mel frames to 25 Hz before the 3-layer Bi-GRU.
- **CTC Mechanics:** Exact `input_lengths`, flattened 1D `targets_flat`, `F.log_softmax(dim=-1)`, `[T, B, C]` layout."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure project root is on sys.path whether run from root or notebooks/
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import OverfitSpeechDataset, ctc_collate_fn
from src.decoder import GreedyCTCDecoder, compute_cer, compute_wer, evaluate_predictions
from src.features import MelSpectrogramExtractor
from src.model import EdgeCTCSpeechModel, ModelConfig, conv1d_output_length
from src.tokenizer import CharTokenizer

print(f"PyTorch: {torch.__version__} | Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Project Root: {ROOT}")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Data & Feature Extraction (LibriSpeech `dev-clean` 16-Sample Subset)
We load 16 genuine 16kHz utterances from `data/samples/manifest.json`, extract 80-bin Log-Mel spectrograms (`[time_i, 80]`), and tokenize transcripts with `CharTokenizer` (`[BLANK]=0`, `' '`, `"'"`, `a-z`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """tokenizer = CharTokenizer()
extractor = MelSpectrogramExtractor(sample_rate=16000, n_fft=400, hop_length=160, n_mels=80)
dataset = OverfitSpeechDataset(ROOT / "data" / "samples" / "manifest.json", extractor, tokenizer)

print(f"Vocab size: {tokenizer.vocab_size} -> {tokenizer.get_vocab()}")
print(f"Dataset samples: {len(dataset)}\\n")
for i in range(len(dataset)):
    item = dataset[i]
    print(
        f"[{i+1:02d}] {item['id']} | {item['duration_sec']:5.2f}s | "
        f"mel={tuple(item['mel'].shape)} | target_len={len(item['target_ids']):2d} | "
        f"'{item['transcript']}'"
    )"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### Visualize Sample Log-Mel Spectrogram & Collate Tensor Shapes
Verify padding of variable-length Mel sequences, exact `input_lengths` recording, and 1D flattening of `targets_flat` required by `nn.CTCLoss`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """sample0 = dataset[0]
fig, ax = plt.subplots(figsize=(11, 3.2))
im = ax.imshow(sample0["mel"].T.numpy(), aspect="auto", origin="lower", cmap="viridis")
ax.set_title(f"Log-Mel Spectrogram: {sample0['id']} ({sample0['duration_sec']}s)")
ax.set_xlabel("Time Frames (10ms hop)")
ax.set_ylabel("Mel Filterbank Bin (0-79)")
fig.colorbar(im, ax=ax, label="Normalized Log Energy")
plt.tight_layout()
plt.show()

batch = ctc_collate_fn([dataset[i] for i in range(len(dataset))])
print("Collated batch tensor shapes:")
print("  mel_specs     :", tuple(batch["mel_specs"].shape), "  # [batch, max_time_in, n_mels]")
print("  input_lengths :", tuple(batch["input_lengths"].shape), "         # [batch]")
print("  targets_flat  :", tuple(batch["targets_flat"].shape), "       # [sum(target_lengths)]")
print("  target_lengths:", tuple(batch["target_lengths"].shape), "         # [batch]")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Custom Model Architecture (`EdgeCTCSpeechModel`)
Our sequence model stacks:
1. **1D-CNN Temporal Downsampling Frontend (`4×` reduction):** Two `Conv1d(..., kernel_size=5, stride=2, padding=2)` layers plus one context `Conv1d(..., kernel_size=3, stride=1, padding=1)` layer. Each stride-2 layer halves sequence length via `L_out = floor((L_in + 2*p - (k - 1) - 1)/s) + 1 = ceil(L_in / 2)`.
2. **Packed 3-Layer Bidirectional GRU:** Uses `pack_padded_sequence` with exact `output_lengths` so trailing padding never affects recurrent states.
3. **Linear CTC Head:** Projects `[batch, time_out, 512]` to `[batch, time_out, 29]`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

model_cfg = ModelConfig(n_mels=80, vocab_size=tokenizer.vocab_size, dropout=0.0)
model = EdgeCTCSpeechModel(model_cfg).to(device)
decoder = GreedyCTCDecoder(tokenizer)

params = model.count_parameters()
print("Trainable parameters:", params)

# Verify exact downsampled lengths and CTC alignment condition (T_out >= U)
with torch.no_grad():
    sample_logits, out_lens, trace = model(
        batch["mel_specs"].to(device),
        batch["input_lengths"].to(device),
        return_trace=True,
    )
print("Observed forward pass shapes:", json.dumps(trace, indent=2))
assert torch.all(out_lens.cpu() >= batch["target_lengths"]), "CTC length constraint violated!"
print("Verified: output_lengths >= target_lengths for all 16 samples.")"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Training Loop & Connectionist Temporal Classification (`CTCLoss`)
We optimize `nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)` using `AdamW` + `CosineAnnealingLR` and gradient norm clipping (`max_norm=5.0`). Logits are converted with `F.log_softmax(logits, dim=-1)` and transposed to `[time_out, batch, vocab_size]`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """EPOCHS = 300
TARGET_LOSS = 0.005

loader = DataLoader(dataset, batch_size=len(dataset), shuffle=True, collate_fn=ctc_collate_fn)
ctc_loss_fn = nn.CTCLoss(blank=tokenizer.BLANK_ID, reduction="mean", zero_infinity=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=2e-4)

loss_history, cer_history, wer_history, exact_history = [], [], [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for b in loader:
        mel_specs = b["mel_specs"].to(device)          # shape: [batch, time_in, n_mels]
        input_lengths = b["input_lengths"].to(device)  # shape: [batch]
        targets_flat = b["targets_flat"].to(device)    # shape: [sum(target_lengths)]
        target_lengths = b["target_lengths"].to(device)# shape: [batch]

        optimizer.zero_grad()
        logits, output_lengths = model(mel_specs, input_lengths)  # [batch, time_out, 29]

        log_probs = F.log_softmax(logits, dim=-1)      # shape: [batch, time_out, 29]
        log_probs_ctc = log_probs.transpose(0, 1)      # shape: [time_out, batch, 29]

        loss = ctc_loss_fn(log_probs_ctc, targets_flat, output_lengths, target_lengths)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        epoch_loss += float(loss.item())

    scheduler.step()

    model.eval()
    with torch.no_grad():
        ev_logits, ev_out_lens = model(
            batch["mel_specs"].to(device), batch["input_lengths"].to(device)
        )
        preds = decoder.decode_batch(ev_logits, ev_out_lens)
        cer, wer, exact = evaluate_predictions(preds, batch["transcripts"])

    loss_history.append(epoch_loss)
    cer_history.append(cer)
    wer_history.append(wer)
    exact_history.append(exact)

    if epoch == 1 or epoch % 25 == 0 or (exact == len(dataset) and epoch_loss <= TARGET_LOSS):
        print(
            f"Epoch {epoch:03d}/{EPOCHS} | CTC Loss: {epoch_loss:.5f} | "
            f"CER: {cer*100:5.2f}% | WER: {wer*100:5.2f}% | Exact: {exact}/{len(dataset)}"
        )

    if exact == len(dataset) and epoch_loss <= TARGET_LOSS:
        print(f"\\nOverfit target reached at Epoch {epoch}! Final CTC Loss = {epoch_loss:.6f}")
        break"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """### Training Loss & Error Rate Curves"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8))

ax1.plot(loss_history, color="#0891b2", linewidth=2)
ax1.set_yscale("log")
ax1.set_title("CTC Loss Convergence (Log Scale)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("CTC Loss")
ax1.grid(True, alpha=0.3)

ax2.plot([c * 100 for c in cer_history], label="CER (%)", color="#059669", linewidth=2)
ax2.plot([w * 100 for w in wer_history], label="WER (%)", color="#d97706", linewidth=1.8, alpha=0.85)
ax2.set_title("Greedy Decoding Error Rates")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Error Rate (%)")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Greedy CTC Decoding & Final 16/16 Verification
We run our `GreedyCTCDecoder` (`argmax` -> collapse consecutive duplicates -> remove `[BLANK]`) across all 16 utterances and inspect a step-by-step frame trace."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """model.eval()
exact_count = 0
with torch.no_grad():
    final_logits, final_out_lens = model(
        batch["mel_specs"].to(device), batch["input_lengths"].to(device)
    )

print("=== FINAL OVERFIT TRANSCRIPTION RESULTS (16/16 SAMPLES) ===\\n")
for i in range(len(dataset)):
    sample_id = batch["ids"][i]
    gt = batch["transcripts"][i]
    decoded = decoder.decode_sequence(final_logits[i], valid_length=int(final_out_lens[i]))
    match = decoded.text == gt
    exact_count += int(match)
    print(f"[{i+1:02d}] {'MATCH' if match else 'DIFF '} | {sample_id}")
    print(f"     GT  : {gt}")
    print(f"     PRED: {decoded.text}")

print(f"\\nTotal Exact Matches: {exact_count} / {len(dataset)}")

# Inspect raw frame-level decoding trace on sample 0
trace0 = decoder.decode_sequence(final_logits[0], valid_length=int(final_out_lens[0]))
print("\\n--- Step-by-step Greedy CTC Trace (Sample 0, first 60 frames) ---")
print("1. Raw argmax   :", "".join(trace0.raw_tokens[:60]))
print("2. Collapsed    :", "".join(trace0.collapsed_tokens[:40]))
print("3. Blank-removed:", trace0.text)"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook at {out}")


if __name__ == "__main__":
    create_notebook()
