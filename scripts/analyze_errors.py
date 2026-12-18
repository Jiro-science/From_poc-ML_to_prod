"""Where do the models fail? Writes docs/error_analysis.md, measured on the validation set.

    python scripts/analyze_errors.py            # production version of every model

Validation and not test: the analysis may suggest changes, and the test set must not guide any choice.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import ModelRegistry, binarize  # noqa: E402
from quality import align  # noqa: E402
from tagging import load_posts, split  # noqa: E402

REPORT = ROOT / "docs" / "error_analysis.md"
MIN_POSTS = 10  # below, a rate per tag means nothing


def percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def analyze(model, label: str, titles: list[str], Y: np.ndarray) -> list[str]:
    tags, scores = model.tags, model.scores(titles)
    top1 = scores.argmax(axis=1)
    right = Y[np.arange(len(Y)), top1] == 1
    suggested = binarize(scores, model.threshold)
    confidence = scores[np.arange(len(Y)), top1]
    in_top3 = np.array([Y[i, np.argsort(row)[-3:]].any() for i, row in enumerate(scores)])

    support, found = Y.sum(axis=0), (suggested * Y).sum(axis=0)
    per_tag = sorted(((found[i] / support[i], support[i], tags[i]) for i in range(len(tags))
                      if support[i] >= MIN_POSTS))
    show = lambda rows: [[f"`{t}`", n, percent(r)] for r, n, t in rows]

    confusions = Counter((tags[t], tags[top1[i]]) for i in np.flatnonzero(~right) for t in np.flatnonzero(Y[i]))
    bands = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 1.01)]
    by_confidence = [[f"{percent(a)} à {percent(min(b, 1))}", int(m.sum()), percent(right[m].mean())]
                     for a, b in bands if (m := (confidence >= a) & (confidence < b)).any()]

    return [f"## {label}", "",
            f"- Tag n°1 juste : **{percent(right.mean())}** ; un vrai tag parmi les 3 premiers : "
            f"**{percent(in_top3.mean())}**.",
            f"- Au seuil {model.threshold:.2f} : {suggested.sum(axis=1).mean():.1f} tags suggérés par question, pour "
            f"{Y.sum(axis=1).mean():.1f} vrais tags.", "",
            "**Tags les moins bien retrouvés**", "",
            *table(["tag", "questions", "rappel"], show(per_tag[:8])),
            "**Tags les mieux retrouvés**", "",
            *table(["tag", "questions", "rappel"], show(per_tag[::-1][:5])),
            "**Confusions les plus fréquentes** (quand le tag n°1 est faux)", "",
            *table(["vrai tag", "tag n°1 proposé", "nombre"],
                   [[f"`{t}`", f"`{p}`", n] for (t, p), n in confusions.most_common(8)]),
            "**Le score du tag n°1 est-il fiable ?**", "",
            *table(["score du tag n°1", "questions", "tag n°1 juste"], by_confidence)]


def main():
    titles, Y, tags = load_posts(ROOT / "data" / "stackoverflow_posts.csv", 50)
    _, (X_val, Y_val), _ = split(titles, Y)
    X_val = [str(t) for t in X_val]
    registry = ModelRegistry()
    lines = ["# Analyse des erreurs", "",
             f"Généré par `scripts/analyze_errors.py` sur la validation ({len(X_val)} questions), pour la version en "
             f"production de chaque modèle. Tags affichés : au moins {MIN_POSTS} questions.", ""]
    for name, info in registry.describe().items():
        model = registry.get(name)
        lines += analyze(model, f"{info['label']} — {name} {info['production']}", X_val,
                         align(Y_val, tags, model.tags))
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"{REPORT} written")


if __name__ == "__main__":
    main()
