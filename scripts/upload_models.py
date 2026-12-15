"""Publish models/ (every version + the PyTorch checkpoint) to a model repository on the Hugging Face Hub.

    hf auth login                                             # once, with a "write" token
    python scripts/upload_models.py <user>/stackoverflow-tagger

The repository becomes an exact copy of models/ (files that no longer exist locally are removed from it).
The API image downloads the served versions (tfidf/v*, transformer/v*) from it when it is built.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = sys.argv[1]
    if not any(MODELS_DIR.glob("*/v*/meta.json")):
        sys.exit("No model version in models/: run `python src/train.py` (and src/compress.py) first.")
    api = HfApi()
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=MODELS_DIR,
                      ignore_patterns=[".cache/*"], delete_patterns=["*/*"],
                      commit_message="Sync model versions")
    print(f"Done: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
