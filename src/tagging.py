"""Shared data preparation and evaluation for the StackOverflow tag prediction POC."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

SEED = 42


def load_posts(path: str, n_tags: int):
    """Return (titles, Y, tag_names): one row per post, Y is a binary matrix over the n_tags most frequent tags.

    Posts without any of these tags are dropped: the model cannot learn them.
    """
    # keep_default_na=False: "null" is a real StackOverflow tag, not a missing value
    raw = pd.read_csv(path, keep_default_na=False)
    top_tags = raw["tag_name"].value_counts().index[:n_tags]
    posts = (
        raw[raw["tag_name"].isin(top_tags)]
        .groupby("post_id")
        .agg(title=("title", "first"), tags=("tag_name", list))
    )
    mlb = MultiLabelBinarizer(classes=list(top_tags))
    return posts["title"].tolist(), mlb.fit_transform(posts["tags"]), list(mlb.classes_)


def split(titles, Y, val_size=0.15, test_size=0.15):
    """Same train / val / test split for every approach."""
    titles = np.asarray(titles)
    X_tmp, X_test, Y_tmp, Y_test = train_test_split(titles, Y, test_size=test_size, random_state=SEED)
    X_train, X_val, Y_train, Y_val = train_test_split(
        X_tmp, Y_tmp, test_size=val_size / (1 - test_size), random_state=SEED
    )
    return (X_train, Y_train), (X_val, Y_val), (X_test, Y_test)


def binarize(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Tags whose score exceeds the threshold, always keeping at least the top-1 tag (a post has >= 1 tag)."""
    pred = (scores >= threshold).astype(int)
    pred[np.arange(len(scores)), scores.argmax(axis=1)] = 1
    return pred


def tune_threshold(Y_val: np.ndarray, scores_val: np.ndarray) -> float:
    """Global decision threshold maximising micro-F1 on the validation set."""
    grid = np.arange(0.05, 0.95, 0.05)
    f1s = [f1_score(Y_val, binarize(scores_val, t), average="micro", zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def evaluate(Y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = binarize(scores, threshold)
    top1 = scores.argmax(axis=1)
    return {
        "precision@1": Y_true[np.arange(len(Y_true)), top1].mean(),
        "micro_f1": f1_score(Y_true, pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, pred, average="macro", zero_division=0),
    }
