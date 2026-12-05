"""Custom PyTorch CTC overfit training loop and artifact exporter."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import OverfitSpeechDataset, ctc_collate_fn
from src.decoder import GreedyCTCDecoder, compute_cer, compute_wer, evaluate_predictions
from src.features import MelSpectrogramExtractor
from src.model import EdgeCTCSpeechModel, ModelConfig
from src.tokenizer import CharTokenizer


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_overfit(
    manifest_path: str | Path = "data/samples/manifest.json",
    checkpoint_dir: str | Path = "checkpoints",
    epochs: int = 300,
    lr: float = 4e-3,
    target_loss: float = 0.005,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train EdgeCTCSpeechModel from scratch to overfit the tiny audio subset."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CharTokenizer()
    feature_extractor = MelSpectrogramExtractor()
    dataset = OverfitSpeechDataset(manifest_path, feature_extractor, tokenizer)

    # Single-batch DataLoader over all 10-20 samples for clean overfit convergence
    loader = DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=True,
        collate_fn=ctc_collate_fn,
    )

    # Disable dropout for deterministic overfit diagnostic convergence
    model_config = ModelConfig(
        n_mels=feature_extractor.n_mels,
        vocab_size=tokenizer.vocab_size,
        dropout=0.0,
    )
    model = EdgeCTCSpeechModel(model_config).to(device)
    decoder = GreedyCTCDecoder(tokenizer)

    # CTC Loss with [BLANK] = 0 and zero_infinity=True for numerical safety
    ctc_loss_fn = nn.CTCLoss(blank=tokenizer.BLANK_ID, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    history: List[Dict[str, Any]] = []
    best_score = (-1, float("-inf"))  # maximize (exact_matches, -loss)
    start_time = time.perf_counter()

    if verbose:
        params = model.count_parameters()
        print(f"Device: {device} | Samples: {len(dataset)} | Trainable params: {params['total']:,}")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in loader:
            mel_specs = batch["mel_specs"].to(device)        # shape: [batch, time_in, n_mels]
            input_lengths = batch["input_lengths"].to(device)  # shape: [batch]
            targets_flat = batch["targets_flat"].to(device)    # shape: [sum(target_lengths)]
            target_lengths = batch["target_lengths"].to(device)  # shape: [batch]

            optimizer.zero_grad()

            # Forward pass -> logits [batch, time_out, vocab_size], output_lengths [batch]
            logits, output_lengths = model(mel_specs, input_lengths)

            # Verify CTC alignment length constraint: output_lengths >= target_lengths
            if not torch.all(output_lengths >= target_lengths):
                bad = (output_lengths < target_lengths).nonzero(as_tuple=True)[0].tolist()
                raise ValueError(
                    f"CTC length constraint violated at indices {bad}: "
                    f"output_lengths={output_lengths.tolist()} < target_lengths={target_lengths.tolist()}"
                )

            # Apply log_softmax along class dimension and permute to [time_out, batch, vocab_size]
            log_probs = F.log_softmax(logits, dim=-1)  # shape: [batch, time_out, vocab_size]
            log_probs_ctc = log_probs.transpose(0, 1)  # shape: [time_out, batch, vocab_size]

            loss = ctc_loss_fn(log_probs_ctc, targets_flat, output_lengths, target_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss.item())

        scheduler.step()

        # Evaluate greedy decoding on the entire overfit batch
        model.eval()
        with torch.no_grad():
            eval_batch = ctc_collate_fn([dataset[i] for i in range(len(dataset))])
            eval_mels = eval_batch["mel_specs"].to(device)
            eval_in_lens = eval_batch["input_lengths"].to(device)
            eval_logits, eval_out_lens = model(eval_mels, eval_in_lens)
            preds = decoder.decode_batch(eval_logits, eval_out_lens)
            refs = eval_batch["transcripts"]
            cer, wer, exact = evaluate_predictions(preds, refs)

        record = {
            "epoch": epoch,
            "ctc_loss": round(epoch_loss, 6),
            "cer": round(cer, 6),
            "wer": round(wer, 6),
            "exact_matches": exact,
            "total_samples": len(dataset),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        }
        history.append(record)

        score = (exact, -epoch_loss)
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.__dict__,
                    "vocab": tokenizer.get_vocab(),
                    "epoch": epoch,
                    "ctc_loss": epoch_loss,
                    "cer": cer,
                    "wer": wer,
                    "exact_matches": exact,
                },
                checkpoint_path / "stt_overfit_best.pt",
            )

        if verbose and (epoch == 1 or epoch % 10 == 0 or (exact == len(dataset) and epoch_loss <= target_loss)):
            print(
                f"Epoch {epoch:03d}/{epochs} | CTC Loss: {epoch_loss:.5f} | "
                f"CER: {cer*100:.2f}% | WER: {wer*100:.2f}% | Exact: {exact}/{len(dataset)}"
            )

        if exact == len(dataset) and epoch_loss <= target_loss:
            if verbose:
                print(f"Converged at epoch {epoch} with CTC loss {epoch_loss:.6f} and 100% exact match!")
            break

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    # Load best checkpoint and export full inference artifacts for static/web inspection
    best_ckpt = torch.load(checkpoint_path / "stt_overfit_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    sample_results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for item in dataset:
            mel = item["mel"].unsqueeze(0).to(device)  # shape: [1, time_in, n_mels]
            in_len = torch.tensor([item["mel"].size(0)], dtype=torch.long, device=device)
            logits, out_len, trace = model(mel, in_len, return_trace=True)
            probs = F.softmax(logits[0, : int(out_len[0])], dim=-1)  # shape: [time_out, vocab]
            decoded = decoder.decode_sequence(logits[0], valid_length=int(out_len[0]))

            # Compact spectrogram & top posterior heatmap for frontend visualization
            mel_np = item["mel"].cpu().numpy()  # [time_in, 80]
            # Downsample mel along time by 4x to align visually with CTC frames
            step = max(1, mel_np.shape[0] // 100)
            mel_vis = np.round(mel_np[::step, ::2], 2).tolist()  # [<=100, 40]

            # Top-2 probability per frame for compact visualization
            max_probs, max_ids = probs.max(dim=-1)
            frame_confidences = [round(float(p), 3) for p in max_probs.cpu().tolist()]

            sample_results.append(
                {
                    "id": item["id"],
                    "filename": item["filename"],
                    "speaker_id": item["speaker_id"],
                    "chapter_id": item["chapter_id"],
                    "duration_sec": item["duration_sec"],
                    "ground_truth": item["transcript"],
                    "prediction": decoded.text,
                    "exact_match": decoded.text == item["transcript"],
                    "cer": round(compute_cer(decoded.text, item["transcript"]), 4),
                    "wer": round(compute_wer(decoded.text, item["transcript"]), 4),
                    "mel_frames": int(item["mel"].size(0)),
                    "downsampled_frames": int(out_len[0]),
                    "target_length": int(item["target_ids"].size(0)),
                    "tensor_trace": trace,
                    "raw_ctc_tokens": decoded.raw_tokens,
                    "collapsed_ctc_tokens": decoded.collapsed_tokens,
                    "frame_confidences": frame_confidences,
                    "mel_preview": mel_vis,
                }
            )

    summary = {
        "training_time_sec": elapsed_sec,
        "epochs_completed": history[-1]["epoch"],
        "final_ctc_loss": best_ckpt["ctc_loss"],
        "final_cer": best_ckpt["cer"],
        "final_wer": best_ckpt["wer"],
        "exact_matches": best_ckpt["exact_matches"],
        "total_samples": len(dataset),
        "model_params": model.count_parameters(),
        "history": history,
    }

    with (checkpoint_path / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (checkpoint_path / "inference_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(sample_results, f, indent=2)

    if verbose:
        print("\n=== Final Overfit Verification ===")
        for res in sample_results:
            status = "MATCH" if res["exact_match"] else "DIFF"
            print(f"[{status}] {res['id']}: GT='{res['ground_truth']}' | PRED='{res['prediction']}'")

    return {"summary": summary, "samples": sample_results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom PyTorch CTC STT model to overfit 16 samples.")
    parser.add_argument("--manifest", default="data/samples/manifest.json")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=4e-3)
    args = parser.parse_args()
    train_overfit(manifest_path=args.manifest, checkpoint_dir=args.checkpoint_dir, epochs=args.epochs, lr=args.lr)
