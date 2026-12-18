"""Add simple models (scikit-learn, trained in seconds on a CPU): train, tune the cut-off, measure, save a version.

    python scripts/add_simple_models.py                          # every recipe below that has no version yet
    python scripts/add_simple_models.py naive-bayes              # a new version of one of them

To try another classifier, add a line to RECIPES. Then publish with scripts/upload_models.py: the API tests and serves
the new models, and the interface shows them. Neither of them changes.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from import_model import import_model  # noqa: E402
from models import MODELS_DIR  # noqa: E402
from tagging import load_posts, split  # noqa: E402

# name: (label, summary, classifier trained for each tag)
RECIPES = {
    "naive-bayes": ("Naive Bayes", "Probabilité de chaque mot selon le tag.", ComplementNB()),
    "linear-svm": ("SVM linéaire", "Mots-clés pondérés + une frontière linéaire par tag.",
                   LinearSVC(C=0.5, class_weight="balanced")),
}


def add(name: str, models_dir: Path = MODELS_DIR) -> Path:
    label, summary, classifier = RECIPES[name]
    titles, Y, _ = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    (X_train, Y_train), _, _ = split(titles, Y)
    model = make_pipeline(TfidfVectorizer(token_pattern=r"(?u)[\w#+.]*\w[#+]*", sublinear_tf=True),
                          OneVsRestClassifier(classifier)).fit(X_train, Y_train)
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / f"{name}.joblib"
        joblib.dump(model, file)
        return import_model(file, name, models_dir, label=label, summary=summary,
                            description=f"TF-IDF + {type(classifier).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="name", help=f"among: {', '.join(RECIPES)}")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    if unknown := set(args.names) - set(RECIPES):
        parser.error(f"unknown: {', '.join(sorted(unknown))} (available: {', '.join(RECIPES)})")
    for name in args.names or [n for n in RECIPES if not (args.models_dir / n).exists()]:
        add(name, args.models_dir)


if __name__ == "__main__":
    main()
