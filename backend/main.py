"""Full-stack FastAPI server for the Edge CTC Speech-to-Text Overfit System."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.decoder import GreedyCTCDecoder, compute_cer, compute_wer
from src.features import MelSpectrogramExtractor
from src.model import EdgeCTCSpeechModel, ModelConfig
from src.tokenizer import CharTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "samples"
CKPT_DIR = ROOT_DIR / "checkpoints"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


class AppState:
    tokenizer: CharTokenizer
    extractor: MelSpectrogramExtractor
    decoder: GreedyCTCDecoder
    model: EdgeCTCSpeechModel
    device: torch.device
    checkpoint_meta: Dict[str, Any] = {}
    training_history: Dict[str, Any] = {}
    sample_artifacts: List[Dict[str, Any]] = []
    manifest_by_id: Dict[str, Dict[str, Any]] = {}


state = AppState()


def load_runtime_assets() -> None:
    """Load trained PyTorch checkpoint, dataset manifest, and training logs."""
    state.device = torch.device("cpu")
    state.tokenizer = CharTokenizer()
    state.extractor = MelSpectrogramExtractor()
    state.decoder = GreedyCTCDecoder(state.tokenizer)

    ckpt_file = CKPT_DIR / "stt_overfit_best.pt"
    if ckpt_file.exists():
        ckpt = torch.load(ckpt_file, map_location=state.device, weights_only=True)
        cfg_dict = ckpt.get("model_config", {})
        config = ModelConfig(**cfg_dict) if cfg_dict else ModelConfig()
        state.model = EdgeCTCSpeechModel(config).to(state.device)
        state.model.load_state_dict(ckpt["model_state_dict"])
        state.model.eval()
        state.checkpoint_meta = {
            "loaded": True,
            "epoch": ckpt.get("epoch", 0),
            "ctc_loss": ckpt.get("ctc_loss", 0.0),
            "cer": ckpt.get("cer", 0.0),
            "wer": ckpt.get("wer", 0.0),
            "exact_matches": ckpt.get("exact_matches", 0),
        }
    else:
        state.model = EdgeCTCSpeechModel().to(state.device)
        state.model.eval()
        state.checkpoint_meta = {"loaded": False}

    history_file = CKPT_DIR / "training_history.json"
    if history_file.exists():
        with history_file.open("r", encoding="utf-8") as f:
            state.training_history = json.load(f)

    artifacts_file = CKPT_DIR / "inference_artifacts.json"
    if artifacts_file.exists():
        with artifacts_file.open("r", encoding="utf-8") as f:
            state.sample_artifacts = json.load(f)

    manifest_file = DATA_DIR / "manifest.json"
    if manifest_file.exists():
        with manifest_file.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
            state.manifest_by_id = {item["id"]: item for item in manifest}


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_runtime_assets()
    yield


app = FastAPI(
    title="Edge CTC Speech-to-Text Studio",
    description="From-scratch PyTorch 1D-CNN + Bi-GRU CTC Speech-to-Text API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    params = state.model.count_parameters()
    return {
        "status": "ok",
        "device": str(state.device),
        "vocab_size": state.tokenizer.vocab_size,
        "vocab": state.tokenizer.get_vocab(),
        "model_params": params,
        "checkpoint": state.checkpoint_meta,
        "sample_count": len(state.sample_artifacts),
    }


@app.get("/api/samples")
def get_samples() -> Dict[str, Any]:
    items = []
    for art in state.sample_artifacts:
        item = dict(art)
        item["audio_url"] = f"/api/audio/{art['filename']}"
        items.append(item)
    return {"samples": items, "total": len(items)}


@app.get("/api/audio/{filename}")
def get_audio(filename: str):
    safe_name = Path(filename).name
    audio_path = DATA_DIR / safe_name
    if not audio_path.exists() or audio_path.suffix.lower() not in {".wav", ".flac"}:
        raise HTTPException(status_code=404, detail="Audio sample not found")
    return FileResponse(str(audio_path), media_type="audio/wav")


@app.get("/api/training-history")
def get_training_history() -> Dict[str, Any]:
    if not state.training_history:
        raise HTTPException(status_code=404, detail="Training history not found")
    return state.training_history


@app.get("/api/architecture")
def get_architecture() -> Dict[str, Any]:
    params = state.model.count_parameters()
    cfg = state.model.config
    return {
        "model_name": "EdgeCTCSpeechModel",
        "zero_pretrained_weights": True,
        "stack": "PyTorch + torchaudio (from scratch)",
        "downsample_factor": state.model.downsample_factor,
        "parameters": params,
        "approx_fp32_mb": round((params["total"] * 4) / (1024 * 1024), 2),
        "feature_extraction": {
            "sample_rate_hz": state.extractor.sample_rate,
            "n_fft": state.extractor.n_fft,
            "hop_length": state.extractor.hop_length,
            "frame_step_ms": round(1000 * state.extractor.hop_length / state.extractor.sample_rate, 1),
            "n_mels": state.extractor.n_mels,
            "normalization": "Per-utterance Log-Mel z-score",
        },
        "layers": [
            {
                "stage": "Input Log-Mel",
                "module": "MelSpectrogramExtractor",
                "output_shape": "[batch, T_in, 80]",
                "stride": 1,
                "notes": "10ms frame hop (100 frames/sec)",
            },
            {
                "stage": "Conv1d Downsampler 1",
                "module": f"Conv1d({cfg.n_mels} -> {cfg.conv_channels_1}, k=5, s=2, p=2) + BN + GELU",
                "output_shape": f"[batch, {cfg.conv_channels_1}, ceil(T_in / 2)]",
                "stride": 2,
                "notes": "2x temporal reduction (20ms/frame)",
            },
            {
                "stage": "Conv1d Downsampler 2",
                "module": f"Conv1d({cfg.conv_channels_1} -> {cfg.conv_channels_2}, k=5, s=2, p=2) + BN + GELU",
                "output_shape": f"[batch, {cfg.conv_channels_2}, ceil(T_in / 4)]",
                "stride": 2,
                "notes": "4x cumulative temporal reduction (40ms/frame)",
            },
            {
                "stage": "Conv1d Context",
                "module": f"Conv1d({cfg.conv_channels_2} -> {cfg.conv_channels_2}, k=3, s=1, p=1) + BN + GELU",
                "output_shape": f"[batch, {cfg.conv_channels_2}, T_out]",
                "stride": 1,
                "notes": "Local acoustic context refinement",
            },
            {
                "stage": "Packed Bi-GRU Encoder",
                "module": f"GRU({cfg.conv_channels_2} -> {cfg.rnn_hidden_size}x2, layers={cfg.rnn_layers}, bidir=True)",
                "output_shape": f"[batch, T_out, {cfg.rnn_hidden_size * 2}]",
                "stride": 1,
                "notes": "pack_padded_sequence prevents padding contamination",
            },
            {
                "stage": "CTC Projection & LogSoftmax",
                "module": f"LayerNorm({cfg.rnn_hidden_size * 2}) -> Linear({cfg.rnn_hidden_size * 2}, {cfg.vocab_size})",
                "output_shape": f"[T_out, batch, {cfg.vocab_size}]",
                "stride": 1,
                "notes": "log_softmax(dim=-1) -> nn.CTCLoss(blank=0)",
            },
        ],
    }


def _run_live_inference(source: Path | bytes, ground_truth: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.perf_counter()
    mel, duration = state.extractor.extract_from_file(source)  # shape: [time_in, 80]
    mel_batch = mel.unsqueeze(0).to(state.device)  # shape: [1, time_in, 80]
    in_lens = torch.tensor([mel.size(0)], dtype=torch.long, device=state.device)

    with torch.no_grad():
        logits, out_lens, trace = state.model(mel_batch, in_lens, return_trace=True)
        valid_out = int(out_lens[0])
        probs = F.softmax(logits[0, :valid_out], dim=-1)  # shape: [valid_out, vocab_size]
        decoded = state.decoder.decode_sequence(logits[0], valid_length=valid_out)

    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    mel_np = mel.cpu().numpy()
    step = max(1, mel_np.shape[0] // 100)
    mel_vis = np.round(mel_np[::step, ::2], 2).tolist()

    max_probs, _ = probs.max(dim=-1)
    frame_confidences = [round(float(p), 3) for p in max_probs.cpu().tolist()]

    # Posterior heatmap over vocabulary for interactive CTC alignment explorer
    # Round to 3 decimals; shape: [valid_out, 29]
    posterior_matrix = np.round(probs.cpu().numpy(), 3).tolist()

    result: Dict[str, Any] = {
        "prediction": decoded.text,
        "duration_sec": round(duration, 3),
        "inference_ms": inference_ms,
        "mel_frames": int(mel.size(0)),
        "downsampled_frames": valid_out,
        "tensor_trace": trace,
        "raw_ctc_tokens": decoded.raw_tokens,
        "collapsed_ctc_tokens": decoded.collapsed_tokens,
        "frame_confidences": frame_confidences,
        "mel_preview": mel_vis,
        "posterior_matrix": posterior_matrix,
        "vocab": state.tokenizer.get_vocab(),
    }

    if ground_truth is not None:
        norm_gt = state.tokenizer.normalize_text(ground_truth)
        result["ground_truth"] = norm_gt
        result["exact_match"] = decoded.text == norm_gt
        result["cer"] = round(compute_cer(decoded.text, norm_gt), 4)
        result["wer"] = round(compute_wer(decoded.text, norm_gt), 4)

    return result


@app.post("/api/transcribe")
async def transcribe(
    sample_id: Optional[str] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    if sample_id:
        rec = state.manifest_by_id.get(sample_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
        audio_path = DATA_DIR / rec["filename"]
        res = _run_live_inference(audio_path, ground_truth=rec["transcript"])
        res["sample_id"] = sample_id
        res["audio_url"] = f"/api/audio/{rec['filename']}"
        return res

    if file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        try:
            res = _run_live_inference(raw_bytes)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode audio file (upload 16kHz/44.1kHz WAV or FLAC): {exc}",
            ) from exc
        res["sample_id"] = file.filename or "uploaded_audio"
        return res

    raise HTTPException(status_code=400, detail="Provide either 'sample_id' or an uploaded 'file'.")


# Serve compiled React frontend if present (unified full-stack Render deployment)
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
