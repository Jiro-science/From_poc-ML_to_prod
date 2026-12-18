"""Train a third, very small model to demonstrate the deployment of a new model without changing the code.

    python scripts/train_demo_model.py          # writes demo_model.joblib, then see scripts/import_model.py
"""
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tagging import load_posts, split  # noqa: E402


def main():
    titles, Y, _ = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    (X_train, Y_train), _, _ = split(titles, Y)
    model = make_pipeline(TfidfVectorizer(token_pattern=r"(?u)[\w#+.]*\w[#+]*", sublinear_tf=True),
                          OneVsRestClassifier(ComplementNB()))
    joblib.dump(model.fit(X_train, Y_train), ROOT / "demo_model.joblib")
    print("demo_model.joblib written")


if __name__ == "__main__":
    main()
