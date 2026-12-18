"""Unit tests: one function at a time, without the API, the interface or a trained model."""
import io
import json

import numpy as np
import pytest
from fastapi import HTTPException

import models
from api import MAX_BATCH, FeedbackStore, read_titles
from quality import cutoff_table
from tagging import binarize, evaluate, load_posts, split, tune_threshold

SCORES = np.array([[0.9, 0.6, 0.1], [0.2, 0.3, 0.1]])


@pytest.mark.parametrize("threshold,expected", [
    (0.5, [[1, 1, 0], [0, 1, 0]]),   # second title: nothing above the cut-off, the best tag is kept
    (0.6, [[1, 1, 0], [0, 1, 0]]),   # a score equal to the cut-off is accepted
    (0.95, [[1, 0, 0], [0, 1, 0]]),
    (0.0, [[1, 1, 1], [1, 1, 1]]),
])
def test_binarize(threshold, expected):
    assert binarize(SCORES, threshold).tolist() == expected


def test_tune_threshold_separates_right_from_wrong_tags():
    Y = np.array([[1, 1, 0], [1, 0, 0]])
    scores = np.array([[0.9, 0.7, 0.4], [0.8, 0.4, 0.1]])
    assert 0.4 < tune_threshold(Y, scores) <= 0.7


def test_evaluate():
    metrics = evaluate(np.array([[1, 0, 0], [1, 0, 0]]), SCORES, 0.95)  # first title right, second wrong
    assert metrics["precision@1"] == 0.5 and metrics["micro_f1"] == 0.5


def test_split_is_reproducible_and_without_overlap():
    titles = [f"title {i}" for i in range(100)]
    Y = np.eye(100, dtype=int)
    first, second = split(titles, Y), split(titles, Y)
    parts = [set(X) for X, _ in first]
    assert sum(map(len, parts)) == len(set.union(*parts)) == 100  # no title in two parts
    assert all(abs(len(p) - size) <= 1 for p, size in zip(parts, (70, 15, 15)))
    assert all((a[0] == b[0]).all() for a, b in zip(first, second))


def test_load_posts_groups_tags_and_keeps_the_most_frequent(tmp_path):
    path = tmp_path / "posts.csv"
    path.write_text("post_id,title,tag_name\n1,A,sql\n1,A,null\n2,B,sql\n3,C,null\n4,D,rare\n", encoding="utf-8")
    titles, Y, tags = load_posts(path, n_tags=2)
    assert titles == ["A", "B", "C"] and set(tags) == {"sql", "null"}  # "null" is a tag, not a missing value
    assert Y.sum(axis=1).tolist() == [2, 1, 1]


@pytest.mark.parametrize("version,number", [("v1", 1), ("v12", 12), ("latest", -1), ("v1-old", -1)])
def test_version_number(version, number):
    assert models.version_number(version) == number


def test_read_titles():
    assert read_titles("q.csv", "\ufefftitle\n a \nnull\n".encode()) == ["a", "null"]
    assert read_titles("Q.TXT", b"a\n\nb\n") == ["a", "b"]
    with pytest.raises(HTTPException) as error:
        read_titles("q.txt", b"a\n" * (MAX_BATCH + 1))
    assert error.value.status_code == 413


def test_feedback_counts_survive_a_restart(tmp_path):
    path = tmp_path / "feedback.jsonl"
    store = FeedbackStore(path)
    for useful in (True, True, False, True):
        store.add({"model": "tfidf", "version": "v1", "useful": useful})
    assert FeedbackStore(path).summary("tfidf", "v1") == {"count": 4, "useful_rate": 0.75}
    assert store.summary("tfidf", "v2") == {"count": 0, "useful_rate": None}


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, length: int):
        super().__init__(body)
        self.headers = {"Content-Length": str(length)}


def test_hub_files_and_download(monkeypatch, tmp_path):
    listing = json.dumps({"siblings": [{"rfilename": "tfidf/v1/meta.json"}]}).encode()
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout: FakeResponse(listing, len(listing)))
    assert models.hub_files("user/repo") == ["tfidf/v1/meta.json"]
    models.hub_download("user/repo", "f", tmp_path / "a" / "f")
    assert (tmp_path / "a" / "f").read_bytes() == listing


def test_incomplete_download_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(models.urllib.request, "urlopen", lambda url, timeout: FakeResponse(b"half", 8))
    with pytest.raises(OSError, match="incomplete"):
        models.hub_download("user/repo", "f", tmp_path / "f")


def test_cutoff_table():
    rows = {row["threshold"]: row for row in cutoff_table(np.array([[1, 1, 0], [1, 0, 0]]), SCORES)}
    assert len(rows) == 99
    # 0.5: suggests 2 tags for the first title (both right) and 1 for the second (wrong), out of 3 true tags
    assert (rows[0.5]["precision"], rows[0.5]["recall"]) == (0.6667, 0.6667)
    assert rows[0.95]["recall"] == 0.3333 and rows[0.01]["recall"] == 1
