"""Copy trained artifacts and sample WAVs into frontend/public/ for standalone static deployment."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from backend.main import get_architecture, load_runtime_assets


def sync_assets() -> None:
    root = Path(__file__).resolve().parent.parent
    demo_dir = root / "frontend" / "public" / "demo"
    audio_dir = root / "frontend" / "public" / "audio"
    demo_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("training_history.json", "inference_artifacts.json"):
        src = root / "checkpoints" / fname
        if src.exists():
            shutil.copy2(src, demo_dir / fname)

    load_runtime_assets()
    arch = get_architecture()
    with (demo_dir / "architecture.json").open("w", encoding="utf-8") as f:
        json.dump(arch, f, indent=2)

    for wav in (root / "data" / "samples").glob("*.wav"):
        shutil.copy2(wav, audio_dir / wav.name)

    print("Synced demo JSON artifacts and WAV audio clips into frontend/public/.")


if __name__ == "__main__":
    sync_assets()
