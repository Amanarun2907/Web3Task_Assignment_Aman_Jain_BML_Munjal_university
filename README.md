# EdgeCTC Studio — From-Scratch PyTorch Speech-to-Text (Overfit & Full-Stack App)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Zero Pretrained](https://img.shields.io/badge/Pretrained%20Weights-None%20(From%20Scratch)-10b981.svg)](#architecture)
[![Exact Match](https://img.shields.io/badge/Overfit%20Test-16%2F16%20(0%25%20CER%2FWER)-22d3ee.svg)](#results)

A complete, from-scratch **PyTorch Speech-to-Text (STT) pipeline** using **Connectionist Temporal Classification (`nn.CTCLoss`)**, verified on a 16-sample subset of **LibriSpeech `dev-clean`**, paired with an executed Jupyter Notebook, a 1-Page Design Document (`DESIGN.md` / `DESIGN.pdf`), and a full-stack **FastAPI + React/TypeScript** diagnostic & live inference web application.

---

## Strict Constraints Compliance
- **Zero Pre-Trained Weights:** Built and trained strictly from random initialization (no Whisper, Wav2Vec, DeepSpeech, etc.).
- **Zero High-Level STT APIs:** No `transformers.pipeline`, SpeechBrain, or NeMo abstractions.
- **Allowed Stack:** `torch`, `torchaudio`, `soundfile`, custom `nn.Conv1d` + `nn.GRU` + `nn.CTCLoss` + custom greedy CTC decoder.

---

## Overfit Verification Results

| Metric | Observed Value |
| :--- | :--- |
| **Dataset** | 16 utterances from LibriSpeech `dev-clean` (16 kHz mono WAV, `1.91s`–`5.86s`) |
| **Model Parameters** | `974,621` trainable params (~`3.72 MB` FP32) |
| **Temporal Downsampling** | `4x` (`100 Hz` Log-Mel -> `25 Hz` CTC frames via two stride-2 `Conv1d` blocks) |
| **Convergence** | Epoch `136` (`144.99s` on CPU) |
| **Final CTC Loss** | `0.00498` (down from `5.20061` at Epoch 1) |
| **Final CER / WER** | **0.00% CER / 0.00% WER** |
| **Exact Matches** | **16 / 16** verbatim transcriptions |

---

## Repository Structure

```
├── src/
│   ├── fetch_data.py          # Downloads 16 genuine LibriSpeech dev-clean 16kHz WAV clips
│   ├── tokenizer.py           # CharTokenizer: [BLANK]=0, ' ', "'", a-z (29 classes)
│   ├── features.py            # 16kHz -> 80-bin normalized Log-Mel spectrogram extractor
│   ├── dataset.py             # OverfitSpeechDataset + ctc_collate_fn (padding + target flattening)
│   ├── model.py               # EdgeCTCSpeechModel (1D-CNN 4x downsampler + Packed 2-layer Bi-GRU)
│   ├── decoder.py             # GreedyCTCDecoder (argmax -> collapse repeats -> strip [BLANK]) + CER/WER
│   └── train.py               # Custom CTC training loop + checkpoint & artifact exporter
├── notebooks/
│   └── stt_ctc_overfit.ipynb  # Clean, documented, executed notebook with training outputs & plots
├── backend/
│   └── main.py                # FastAPI server (live PyTorch inference + static React serving)
├── frontend/                  # React + TypeScript + Vite workbench (spectrograms, CTC trace, mic)
├── checkpoints/               # Saved PyTorch checkpoint (stt_overfit_best.pt) & training logs
├── data/samples/              # 16 LibriSpeech dev-clean WAVs + manifest.json
├── tests/
│   └── test_stt_pipeline.py   # Unit & integration tests (tokenizer, Conv1d lengths, CTCLoss, decoder)
├── DESIGN.md / DESIGN.pdf     # 1-Page Architecture & CTC Downsampling Design Document
├── render.yaml                # One-click Render full-stack Web Service blueprint
├── netlify.toml               # Netlify static deployment config
└── Dockerfile                 # Containerized full-stack build
```

---

## Quickstart (Local Full-Stack & Training)

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
pytest -v tests/test_stt_pipeline.py
```

### 3. Train / Re-run the Overfit Test
```bash
python -u -m src.train --epochs 300 --lr 4e-3
```

### 4. Run the Full-Stack Application Locally
```bash
cd frontend && npm ci && npm run build && cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser to explore:
- All 16 LibriSpeech `dev-clean` samples with audio playback, Log-Mel spectrograms, tensor shape traces, and frame-by-frame greedy CTC decoding
- Live PyTorch inference via uploaded `.wav`/`.flac` audio or in-browser 16 kHz microphone recording
- Interactive CTC Loss, CER, and WER convergence chart
- Layer-by-layer architecture & Conv1d downsampling equations

---

## Deployment

### Option A: Full-Stack on Render (Recommended — Live PyTorch Backend + Frontend)
This repo includes `render.yaml` and `Dockerfile`:
1. Push/connect this GitHub repo in **Render -> New Blueprint** (uses `render.yaml`).
2. Render automatically installs Python dependencies, builds `frontend/dist`, and starts `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`.

### Option B: Netlify / Render Static Site
This repo includes `netlify.toml` and synced static demo artifacts (`frontend/public/demo/` + `frontend/public/audio/`):
1. Connect this GitHub repo in **Netlify** (auto-detects `netlify.toml`, builds `frontend/` -> `dist`).
2. Optionally set `VITE_API_BASE=https://<your-render-service>.onrender.com` in Netlify environment variables to connect live PyTorch inference to the Render backend.
