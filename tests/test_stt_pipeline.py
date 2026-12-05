"""Unit and integration tests for the custom PyTorch CTC STT pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dataset import ctc_collate_fn
from src.decoder import GreedyCTCDecoder, compute_cer, compute_wer
from src.model import EdgeCTCSpeechModel, ModelConfig, conv1d_output_length
from src.tokenizer import CharTokenizer


def test_tokenizer_vocab_and_normalization():
    tok = CharTokenizer()
    assert tok.vocab_size == 29
    assert tok.BLANK_ID == 0
    assert tok.id_to_token[0] == "[BLANK]"
    assert tok.normalize_text("Hello, World! It's 2026.") == "hello world it's"
    ids = tok.encode("hello world it's")
    assert 0 not in ids
    assert tok.decode_ids(ids) == "hello world it's"


def test_conv1d_output_length_matches_actual_tensor():
    model = EdgeCTCSpeechModel(ModelConfig(n_mels=80, vocab_size=29))
    lengths = torch.tensor([400, 401, 317, 250], dtype=torch.long)
    mel_batch = torch.randn(4, int(lengths.max()), 80)

    logits, out_lengths = model(mel_batch, lengths)
    assert logits.shape[0] == 4
    assert logits.shape[2] == 29
    assert int(out_lengths.max()) == logits.shape[1]

    # Verify exact single-layer conv1d formula
    expected_1 = conv1d_output_length(lengths, kernel_size=5, stride=2, padding=2)
    expected_2 = conv1d_output_length(expected_1, kernel_size=5, stride=2, padding=2)
    assert torch.equal(out_lengths, expected_2)


def test_ctc_collate_and_loss_backward():
    tok = CharTokenizer()
    batch = [
        {
            "id": "s1",
            "mel": torch.randn(320, 80),
            "target_ids": torch.tensor(tok.encode("hello world"), dtype=torch.long),
            "transcript": "hello world",
        },
        {
            "id": "s2",
            "mel": torch.randn(211, 80),
            "target_ids": torch.tensor(tok.encode("speech"), dtype=torch.long),
            "transcript": "speech",
        },
    ]
    collated = ctc_collate_fn(batch)
    assert collated["mel_specs"].shape == (2, 320, 80)
    assert collated["input_lengths"].tolist() == [320, 211]
    assert collated["target_lengths"].tolist() == [11, 6]
    assert collated["targets_flat"].shape == (17,)

    model = EdgeCTCSpeechModel()
    logits, out_lens = model(collated["mel_specs"], collated["input_lengths"])
    log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T, B, C]
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    loss = ctc(log_probs, collated["targets_flat"], out_lens, collated["target_lengths"])
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0


def test_greedy_ctc_decoder_collapse_and_blank_rules():
    tok = CharTokenizer()
    decoder = GreedyCTCDecoder(tok)

    # Sequence: [BLANK, h, h, e, BLANK, l, l, BLANK, l, o] -> "hello"
    seq_tokens = ["[BLANK]", "h", "h", "e", "[BLANK]", "l", "l", "[BLANK]", "l", "o"]
    T = len(seq_tokens)
    logits = torch.full((T, tok.vocab_size), -10.0)
    for t, ch in enumerate(seq_tokens):
        logits[t, tok.token_to_id[ch]] = 10.0

    decoded = decoder.decode_sequence(logits)
    assert decoded.text == "hello"
    assert compute_cer("hello", "hello") == 0.0
    assert compute_wer("hello world", "hello there") == 0.5


def test_fastapi_endpoints_and_live_inference():
    from pathlib import Path
    from fastapi.testclient import TestClient
    from backend.main import app

    if not Path("checkpoints/stt_overfit_best.pt").exists():
        return

    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["checkpoint"]["loaded"] is True
        assert h_json["checkpoint"]["exact_matches"] == 16

        s = client.get("/api/samples")
        assert s.status_code == 200
        samples = s.json()["samples"]
        assert len(samples) == 16

        hist = client.get("/api/training-history")
        assert hist.status_code == 200
        assert hist.json()["final_cer"] == 0.0

        arch = client.get("/api/architecture")
        assert arch.status_code == 200
        assert arch.json()["downsample_factor"] == 4

        tx = client.post("/api/transcribe", data={"sample_id": samples[0]["id"]})
        assert tx.status_code == 200
        tx_json = tx.json()
        assert tx_json["exact_match"] is True
        assert tx_json["prediction"] == samples[0]["ground_truth"]
