import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import create_app
from models import MODELS_DIR, TfidfTagModel, load_models

@pytest.fixture(scope="module")
def client(tiny_model):
    with TestClient(create_app({"tfidf": tiny_model})) as c:
        yield c


def test_health_lists_loaded_models(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert list(r.json()["models"]) == ["tfidf"]


def test_predict_single_question(client):
    r = client.post("/predict", json={"title": "python read csv file"}, params={"k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "tfidf"
    assert body["tags"][0] == "python"
    assert [t["tag"] for t in body["top_k"]][0] == "python"
    assert len(body["top_k"]) == 2
    scores = [t["score"] for t in body["top_k"]]
    assert scores == sorted(scores, reverse=True)


def test_predict_always_returns_at_least_one_tag(client):
    body = client.post("/predict", json={"title": "zzz qqq"}).json()
    assert len(body["tags"]) >= 1


@pytest.mark.parametrize("payload", [{"title": ""}, {}, {"title": "x" * 301}])
def test_predict_rejects_invalid_title(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_unknown_or_unloaded_model(client):
    assert client.post("/predict", json={"title": "sql"}, params={"model": "gpt"}).status_code == 422
    r = client.post("/predict", json={"title": "sql"}, params={"model": "transformer"})
    assert r.status_code == 400 and "not loaded" in r.json()["detail"]


def test_batch_csv(client):
    csv = "id,title\n1,sql join two tables\n2,javascript promise\n3,\n"
    r = client.post("/predict/batch", files={"file": ("questions.csv", csv, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2  # empty title skipped
    assert [p["tags"][0] for p in body["predictions"]] == ["sql", "javascript"]


def test_batch_txt(client):
    txt = "python list comprehension\n\nsql group by\n"
    r = client.post("/predict/batch", files={"file": ("questions.txt", txt, "text/plain")}, params={"k": 1})
    assert r.status_code == 200
    assert [p["title"] for p in r.json()["predictions"]] == ["python list comprehension", "sql group by"]
    assert all(len(p["top_k"]) == 1 for p in r.json()["predictions"])


@pytest.mark.parametrize("name,content,expected", [
    ("q.csv", "question\nsql join\n", "'title' column"),
    ("q.csv", "title\n\n", "no title"),
    ("q.json", '{"title": "sql"}', ".csv"),
    ("q.txt", b"\xff\xfe\x00bad", "UTF-8"),
])
def test_batch_rejects_bad_files(client, name, content, expected):
    r = client.post("/predict/batch", files={"file": (name, content)})
    assert r.status_code == 400
    assert expected in r.json()["detail"]


def test_no_model_loaded_returns_503():
    with TestClient(create_app({})) as c:
        assert c.post("/predict", json={"title": "sql"}).status_code == 503


def test_tfidf_save_and_load_round_trip(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "tfidf")
    reloaded = TfidfTagModel.load(tmp_path / "tfidf")
    titles = ["python file", "sql join"]
    assert reloaded.tags == tiny_model.tags and reloaded.threshold == tiny_model.threshold
    np.testing.assert_allclose(reloaded.scores(titles), tiny_model.scores(titles))


@pytest.mark.skipif(not (MODELS_DIR / "tfidf" / "meta.json").exists(), reason="run src/train.py first")
def test_saved_models_load_and_predict():
    for name, model in load_models().items():
        result = model.predict(["How to merge two dictionaries in Python?"], k=5)[0]
        assert len(result["top_k"]) == 5 and result["tags"], name
