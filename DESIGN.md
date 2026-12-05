# 1-Page Design Document: Edge-Optimized Speech-to-Text (CTC)

**Author:** Aman Jain (BML Munjal University)  
**Stack:** PyTorch + `torchaudio` (Zero Pre-Trained Weights, Zero High-Level STT APIs)  
**Overfit Benchmark:** **16 / 16 Exact Matches** (0.00% CER, 0.00% WER, CTC Loss `0.00498` at Epoch 136 in `144.99s` on CPU)

---

## 1. Problem Framing & Edge-First Constraints
On-device Speech-to-Text (STT) requires low memory footprint, deterministic tensor shapes, and fast sequential inference without cloud dependencies or multi-hundred-megabyte pre-trained backbones. We build `EdgeCTCSpeechModel` completely from scratch (`974,621` parameters, **~3.72 MB FP32**), trained on 16 genuine 16 kHz utterances from **LibriSpeech `dev-clean`** (`1.91s`–`5.86s`, including apostrophes and double-letter words).

- **Acoustic Features:** 16 kHz mono waveforms -> 80-bin Log-Mel spectrograms (`n_fft=400` / 25 ms window, `hop_length=160` / 10 ms stride -> **100 frames/sec**), normalized per utterance to zero mean and unit variance.
- **Character Tokenizer (`vocab_size = 29`):** Index `0` = `[BLANK]` (strictly required by `nn.CTCLoss`), `1` = `' '`, `2` = `"'"`, `3–28` = `a–z`.

---

## 2. Chosen Architecture (`1D-CNN` Downsampler + Packed `Bi-GRU` + CTC Head)

| Stage | Module Specification | Output Tensor Shape | Temporal Rate |
| :--- | :--- | :--- | :--- |
| **Input** | Normalized Log-Mel Spectrogram | `[B, T_in, 80]` | 100 Hz (10 ms) |
| **Conv Block 1** | `Conv1d(80 -> 96, k=5, s=2, p=2) + BN + GELU` | `[B, 96, ceil(T_in / 2)]` | 50 Hz (20 ms) |
| **Conv Block 2** | `Conv1d(96 -> 160, k=5, s=2, p=2) + BN + GELU` | `[B, 160, ceil(T_in / 4)]` | 25 Hz (40 ms) |
| **Conv Block 3** | `Conv1d(160 -> 160, k=3, s=1, p=1) + BN + GELU` | `[B, 160, T_out]` | 25 Hz (40 ms) |
| **Sequence Encoder** | Packed 2-Layer Bidirectional GRU (`hidden=160/dir`) | `[B, T_out, 320]` | 25 Hz (40 ms) |
| **CTC Projection** | `LayerNorm(320) -> Linear(320, 29) -> LogSoftmax` | `[T_out, B, 29]` | 25 Hz (40 ms) |

Packing the Bi-GRU input via `nn.utils.rnn.pack_padded_sequence` using exact `output_lengths` prevents right-zero-padding frames from corrupting bidirectional hidden states.

---

## 3. Convolutional Stride, Downsampling Factor & CTC `input_lengths`
Passing raw 100 Hz Mel frames directly into recurrent layers inflates memory and sequential BPTT steps by 4x. We choose a **4x temporal downsampling factor** via two stride-2 `Conv1d` layers (`100 Hz -> 25 Hz`, i.e., **40 ms per CTC frame**).

For variable-length padded batches, exact unpadded frame counts are propagated through each `Conv1d` layer using PyTorch's exact output length equation:

$$L_{\text{out}} = \left\lfloor \frac{L_{\text{in}} + 2 \cdot \text{padding} - \text{dilation} \cdot (\text{kernel\_size} - 1) - 1}{\text{stride}} \right\rfloor + 1$$

With `kernel_size=5, stride=2, padding=2, dilation=1`, each stride-2 layer simplifies cleanly to $\lfloor (L_{\text{in}} - 1) / 2 \rfloor + 1 = \lceil L_{\text{in}} / 2 \rceil$, guaranteeing `output_lengths[i]` matches the exact valid frame count along `logits.size(1)`.

**Why 4x (and not 8x) for CTC Alignment:** `nn.CTCLoss` requires $T_{\text{out}} \ge U + R_{\text{repeats}}$, where $U$ is the target character length and $R_{\text{repeats}}$ counts consecutive identical characters that require an intervening `[BLANK]` token (e.g., `l [BLANK] l` in *little*). At 25 Hz (40 ms/frame), a typical 4.5s utterance yields $T_{\text{out}} = 113$ frames for ~65 target characters (~1.7x safety margin), whereas 8x downsampling (12.5 Hz) risks $T_{\text{out}} < U + R_{\text{repeats}}$ during fast speech.

---

## 4. CTC Loss Mechanics, Greedy Decoding & Production Next Steps
- **CTC Loss Contract:** In `ctc_collate_fn`, variable-length targets are concatenated into a flattened 1D tensor `targets_flat` of shape `[sum(target_lengths)]` alongside 1D `target_lengths` and downsampled `input_lengths`. Model logits are converted via `F.log_softmax(logits, dim=-1)` and permuted to `[T_out, B, 29]` for `nn.CTCLoss(blank=0, zero_infinity=True)`.
- **Greedy Decoder:** Applies `argmax(dim=-1)`, collapses consecutive duplicate IDs *before* stripping `[BLANK]` (preserving doubled letters), and removes `[BLANK]` (`0`) to emit readable text.
- **Next Steps for Generalization:** (1) Enable `dropout=0.15` + SpecAugment/speed perturbation and train on full LibriSpeech 960h, (2) add shallow KenLM beam-search decoding, and (3) apply INT8 dynamic quantization + causal/chunked layers for real-time streaming on-device deployment.
