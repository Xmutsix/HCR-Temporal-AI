"""Download EmbeddingGemma 2 into the project for offline use."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "google/embeddinggemma-2"
DEFAULT_DIR = ROOT / "models" / "embeddinggemma-2"
REQUIRED = (
    "config.json", "model.safetensors", "modules.json",
    "config_sentence_transformers.json", "tokenizer.json",
    "tokenizer.model", "preprocessor_config.json", "processor_config.json",
    "1_Pooling/config.json", "2_Normalize/config.json",
)

def main():
    parser = argparse.ArgumentParser(description="Download Google EmbeddingGemma 2 locally.")
    parser.add_argument("--target", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    target = args.target if args.target.is_absolute() else ROOT / args.target
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Missing huggingface_hub. Run INSTALL_EMBEDDINGGEMMA.bat first.") from exc

    print(f"Model: {MODEL_ID}")
    print(f"Destination: {target}")
    print("Repository size is about 1.5 GB. Download may take a while.")
    print("If Hugging Face is unreachable, configure your network/VPN and run again.")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(target),
        max_workers=4,
    )
    missing = [name for name in REQUIRED if not (target / name).is_file()]
    if missing:
        raise SystemExit("Download incomplete; missing: " + ", ".join(missing))
    info = {
        "model_id": MODEL_ID,
        "local_path": str(target),
        "purpose": "text+vision image embeddings; audio encoder disabled at load",
        "download_complete": True,
    }
    (target / "hcr_download.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nDOWNLOAD COMPLETE")
    print(f"Local model: {target}")
    print("The runtime will load this local directory without contacting Hugging Face.")

if __name__ == "__main__":
    main()
