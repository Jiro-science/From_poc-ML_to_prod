"""Publish the trained models (models/) to a model repository on the Hugging Face Hub.

    hf auth login                                             # once, with a "write" token
    python scripts/upload_models.py <user>/stackoverflow-tagger

The deployed app then downloads them at startup (MODEL_REPO variable of the Space).
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = sys.argv[1]
    if not any(MODELS_DIR.glob("*/meta.json")):
        sys.exit("No trained model in models/: run `python src/train.py` first.")
    api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=MODELS_DIR,
                      commit_message="Upload trained tag models")
    print(f"Done: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
