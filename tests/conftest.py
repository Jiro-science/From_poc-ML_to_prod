"""Shared fixture: a TF-IDF model trained in a second on a tiny hand-made dataset."""
import numpy as np
import pytest

from models import TfidfTagModel, build_tfidf_pipeline

TAGS = ["python", "javascript", "sql"]
TITLES = {
    "python": ["How to read a file in python", "python list comprehension with condition",
               "python dictionary merge", "pandas dataframe python filter rows", "python virtualenv pip install"],
    "javascript": ["javascript array map function", "how to bind click event in javascript",
                   "javascript promise async await", "javascript closure in loop", "node javascript require module"],
    "sql": ["sql join two tables", "sql group by count", "select distinct rows sql query",
            "sql server stored procedure", "mysql sql index performance"],
}


@pytest.fixture(scope="module")
def tiny_model():
    X = [t for tag in TAGS for t in TITLES[tag]]
    Y = np.array([[int(tag == col) for col in TAGS] for tag in TAGS for _ in TITLES[tag]])
    return TfidfTagModel(build_tfidf_pipeline().fit(X, Y), TAGS, threshold=0.5)
