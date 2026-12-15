"""Train the tag models and save them to models/ (what the API serves).

    python src/train.py                   # both models
    python src/train.py --model tfidf     # only TF-IDF (a few seconds)
    python src/train.py --model transformer --epochs 8

Same data, split and threshold tuning as the POC notebook; the test set only measures the saved model.
"""
import argparse
from pathlib import Path

from models import MODELS_DIR, TRANSFORMER_NAME, train_tfidf, train_transformer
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
    args = parser.parse_args()

    titles, Y, tags = load_posts(args.data, N_TAGS)
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = split(titles, Y)
    print(f"{len(titles)} posts | train {len(X_train)} / val {len(X_val)} / test {len(X_test)}")

    trained = []
    if args.model in ("tfidf", "all"):
        trained.append((train_tfidf(X_train, Y_train, X_val, Y_val, tags), args.out / "tfidf"))
    if args.model in ("transformer", "all"):
        directory = args.out / "transformer"
        model = train_transformer(X_train, Y_train, X_val, Y_val, tags, checkpoint_dir=directory,
                                  model_name=args.transformer_name, epochs=args.epochs)
        trained.append((model, directory))

    for model, directory in trained:
        test = evaluate(Y_test, model.scores(X_test), model.threshold)
        model.metrics.update({f"test_{k}": round(float(v), 4) for k, v in test.items()})
        model.save(directory)
        print(f"{model.name}: test {model.metrics} -> {directory}")


if __name__ == "__main__":
    main()
