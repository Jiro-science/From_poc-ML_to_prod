"""Train the tag models. Every run creates a new version, nothing is overwritten.

    python src/train.py --model tfidf                         # new version models/tfidf/v<N> (a few seconds)
    python src/train.py --model tfidf --tfidf-features word   # lighter variant (words only)
    python src/train.py --model transformer --epochs 8        # PyTorch checkpoint in models/checkpoints/transformer
    python src/compress.py                                    # ...then a servable version models/transformer/v<N>

Same data, split and threshold tuning as the POC notebook. Each version stores its validation precision@1
(used to choose the production version) and its test metrics (only reported).
"""
import argparse
from pathlib import Path

from models import MODELS_DIR, next_version_dir
from tfidf import train_tfidf
from transformer import TRANSFORMER_NAME, train_transformer
from tagging import evaluate, load_posts, split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "stackoverflow_posts.csv"
N_TAGS = 50


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["tfidf", "transformer", "all"], default="all")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=MODELS_DIR)
    parser.add_argument("--transformer-name", default=TRANSFORMER_NAME)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--tfidf-features", choices=["word+char", "word"], default="word+char")
    args = parser.parse_args()

    titles, Y, tags = load_posts(args.data, N_TAGS)
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split(titles, Y)
    print(f"{len(titles)} posts | train {len(X_train)} / val {len(X_val)} / test {len(X_test)}")

    trained = []
    if args.model in ("tfidf", "all"):
        model = train_tfidf(X_train, Y_train, X_val, Y_val, tags, char_ngrams=args.tfidf_features == "word+char")
        trained.append((model, next_version_dir("tfidf", args.out)))
    if args.model in ("transformer", "all"):
        directory = args.out / "checkpoints" / "transformer"  # the best epoch, saved after each improvement
        model = train_transformer(X_train, Y_train, X_val, Y_val, tags, checkpoint_dir=directory,
                                  model_name=args.transformer_name, epochs=args.epochs)
        trained.append((model, directory))

    for model, directory in trained:
        val = evaluate(Y_val, model.scores(X_val), model.threshold)
        test = evaluate(Y_test, model.scores(X_test), model.threshold)
        model.metrics.update({"val_precision@1": round(float(val["precision@1"]), 4),
                              **{f"test_{k}": round(float(v), 4) for k, v in test.items()}})
        model.save(directory)
        print(f"{model.name}: {model.metrics} -> {directory}")


if __name__ == "__main__":
    main()
