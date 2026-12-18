"""Shared fixtures: a TF-IDF model trained in a second on a tiny hand-made dataset, and a registry of versions."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import create_app
from models import ModelRegistry, TfidfTagModel
from tfidf import build_tfidf_pipeline

TAGS = ["python", "javascript", "sql"]
TITLES = {
    "python": ["How to read a file in python", "python list comprehension with condition",
               "python dictionary merge", "pandas dataframe python filter rows", "python virtualenv pip install"],
    "javascript": ["javascript array map function", "how to bind click event in javascript",
                   "javascript promise async await", "javascript closure in loop", "node javascript require module"],
    "sql": ["sql join two tables", "sql group by count", "select distinct rows sql query",
            "sql server stored procedure", "mysql sql index performance"],
}


def make_tiny_model(val_precision: float = 0.9, description: str = "tiny model") -> TfidfTagModel:
    X = [t for tag in TAGS for t in TITLES[tag]]
    Y = np.array([[int(tag == col) for col in TAGS] for tag in TAGS for _ in TITLES[tag]])
    return TfidfTagModel(build_tfidf_pipeline().fit(X, Y), TAGS, threshold=0.5, description=description,
                         metrics={"val_precision@1": val_precision, "test_precision@1": val_precision})


@pytest.fixture(scope="session")
def tiny_model():
    return make_tiny_model()


@pytest.fixture(scope="session")
def registry_dir(tmp_path_factory, tiny_model):
    """models/tfidf/v1 (best on validation) and v2 (newer but worse): production must stay v1."""
    root = tmp_path_factory.mktemp("models")
    tiny_model.save(root / "tfidf" / "v1")
    make_tiny_model(val_precision=0.5, description="newer, worse").save(root / "tfidf" / "v2")
    return root


@pytest.fixture
def registry(registry_dir):
    return ModelRegistry(registry_dir, max_extra=1)


@pytest.fixture
def client(registry, tmp_path):
    with TestClient(create_app(registry, feedback_path=tmp_path / "feedback.jsonl")) as c:
        yield c
