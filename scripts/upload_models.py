"""Release: test the new model versions, then publish models/ to a model repository on the Hugging Face Hub.

    hf auth login                                             # once, with a "write" token
    python scripts/upload_models.py <user>/stackoverflow-tagger --dry-run   # tests only
    python scripts/upload_models.py <user>/stackoverflow-tagger [--api https://<api>.onrender.com]

Every version that is not on the Hub yet goes through the technical tests (inference + accuracy, see
src/checks.py and src/quality.py). If one fails, nothing is published. The running API then finds the new versions by itself
(--api asks it to look right away): no image build, no redeployment.

The repository becomes an exact copy of models/ (files that no longer exist locally are removed from it).
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from checks import CheckFailed, require, smoke_test  # noqa: E402
from models import MODELS_DIR, load_model  # noqa: E402
from quality import MEASURES, quality_test, write_measures  # noqa: E402
from tagging import load_posts, split  # noqa: E402


ONLINE_MAX_MB = 400  # MAX_LOADED_MB in docker/api.Dockerfile
NOT_ONLINE = {"torch", "transformers", "tensorflow", "keras", "jax", "xgboost", "lightgbm", "catboost", "fasttext",
              "spacy", "onnx"}  # libraries that the API image does not have


class LikeOnline:
    """Import hook: a version that needs a library missing online must fail here, not once published."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in NOT_ONLINE:
            raise ModuleNotFoundError(f"'{name}' is not installed in the API: convert the model to ONNX")


def test_versions(directories: list[Path]) -> bool:
    titles, Y, tags = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    _, validation, test = split(titles, Y)
    passed = True
    for directory in directories:
        label = f"{directory.parent.name}/{directory.name}"
        try:
            size = sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()) / 2**20
            require(size <= ONLINE_MAX_MB, f"{size:.0f} MB of weights, at most {ONLINE_MAX_MB} MB fit online")
            model = load_model(directory)
            smoke_test(model)
            print(f"PASSED {label}: {quality_test(model, validation, test, tags)}", flush=True)
            write_measures(directory, model, validation, tags)
        except Exception as e:
            passed = False
            print(f"FAILED {label}: {e if isinstance(e, CheckFailed) else repr(e)}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo")
    parser.add_argument("--api", help="URL of the running API, asked to look for the new versions")
    parser.add_argument("--dry-run", action="store_true", help="run the tests, publish nothing")
    parser.add_argument("--test-all", action="store_true", help="also test the versions already published")
    args = parser.parse_args()

    local = sorted(p.parent for p in MODELS_DIR.glob("*/v*/meta.json"))
    if not local:
        sys.exit("No model version in models/: run `python src/train.py` (and src/compress.py) first.")
    api = HfApi()
    published = set(api.list_repo_files(args.repo)) if api.repo_exists(args.repo) else set()
    is_new = lambda d: f"{d.parent.name}/{d.name}/meta.json" not in published
    to_test = [d for d in local if args.test_all or is_new(d) or not all((d / m).exists() for m in MEASURES)]
    print(f"{len(local)} versions, {len(to_test)} to test")
    sys.meta_path.insert(0, LikeOnline())
    if to_test and not test_versions(to_test):
        sys.exit("Nothing was published: a version failed its technical tests.")
    if args.dry_run:
        return

    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=MODELS_DIR,
                      ignore_patterns=[".cache/*", ".staging/*"], delete_patterns=["*/*"],
                      commit_message="Sync model versions")
    print(f"Done: https://huggingface.co/{args.repo}")
    if args.api:
        request = urllib.request.Request(f"{args.api.rstrip('/')}/v1/models/refresh", method="POST",
                                         headers={"X-API-Key": os.environ.get("ADMIN_KEY", "")})
        with urllib.request.urlopen(request, timeout=600) as response:
            print("API:", json.load(response))


if __name__ == "__main__":
    main()
