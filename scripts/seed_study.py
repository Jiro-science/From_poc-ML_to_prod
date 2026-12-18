"""How much does the transformer's score depend on chance? Same recipe, same split, several training seeds.

    python scripts/seed_study.py                    # 5 seeds; needs a GPU (about 2 minutes per seed on a T4)

The seeds are fixed in advance and every run is reported: no run is selected, and no model is put in production from
this study. Writes docs/seed_study.json after each seed, so an interrupted study resumes where it stopped.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tagging import evaluate, load_posts, split  # noqa: E402
from transformer import train_transformer  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "seed_study.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--limit", type=int, help="only the first N titles of each set, to try the script")
    args = parser.parse_args()

    titles, Y, tags = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    sets = [(X[:args.limit], y[:args.limit]) for X, y in split(titles, Y)]
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = sets

    runs = json.loads(args.out.read_text(encoding="utf-8"))["runs"] if args.out.exists() else []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        if any(run["seed"] == seed for run in runs):
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as checkpoint:
            model = train_transformer(X_train, Y_train, X_val, Y_val, tags, checkpoint_dir=Path(checkpoint),
                                      epochs=args.epochs, seed=seed, log=lambda message: None)
        test = evaluate(Y_test, model.scores(X_test), model.threshold)
        runs.append({"seed": seed, "best_epoch": model.metrics["best_epoch"], "threshold": model.threshold,
                     "val_precision@1": model.metrics["val_precision@1"],
                     **{f"test_{name}": round(float(value), 4) for name, value in test.items()}})
        values = [run["test_precision@1"] for run in runs]
        summary = {"n_seeds": len(runs), "n_test": len(X_test), "test_precision@1_mean": round(float(np.mean(values)), 4),
                   "test_precision@1_std": round(float(np.std(values, ddof=1)), 4) if len(runs) > 1 else None}
        args.out.write_text(json.dumps({"summary": summary, "runs": runs}, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(runs[-1]), flush=True)
        del model
    print("STUDY", args.out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
