import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import create_app
from models import MODELS_DIR, ModelRegistry, OnnxTagModel, TfidfTagModel, next_version_dir

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def client(registry):
    with TestClient(create_app(registry)) as c:
        yield c


def test_health_lists_versions_and_production(client):
    r = client.get("/health")
    assert r.status_code == 200
    tfidf = r.json()["models"]["tfidf"]
    assert tfidf["production"] == "v1"  # best on validation, although v2 is newer
    assert list(tfidf["versions"]) == ["v1", "v2"]
    assert tfidf["versions"]["v1"]["loaded"] and not tfidf["versions"]["v2"]["loaded"]  # v2: loaded on demand
    assert tfidf["versions"]["v2"]["description"] == "newer, worse"


def test_production_version_answers_by_default(client):
    assert client.post("/predict", json={"title": "sql join"}).json()["version"] == "v1"


def test_an_older_version_can_be_asked_without_changing_production(client):
    r = client.post("/predict", json={"title": "sql join"}, params={"version": "v2"})
    assert r.status_code == 200 and r.json()["version"] == "v2"
    health = client.get("/health").json()["models"]["tfidf"]
    assert health["production"] == "v1" and health["versions"]["v2"]["loaded"]
    batch = client.post("/predict/batch", params={"version": "v2"}, files={"file": ("q.txt", "sql join\n")})
    assert batch.json()["version"] == "v2"


def test_unknown_or_invalid_version(client):
    r = client.post("/predict", json={"title": "sql"}, params={"version": "v9"})
    assert r.status_code == 400 and "does not exist" in r.json()["detail"]
    assert client.post("/predict", json={"title": "sql"}, params={"version": "latest"}).status_code == 422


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
    assert r.status_code == 400 and "does not exist" in r.json()["detail"]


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


def test_no_model_returns_503(tmp_path):
    with TestClient(create_app(ModelRegistry(tmp_path))) as c:
        assert c.post("/predict", json={"title": "sql"}).status_code == 503


def test_tfidf_save_and_load_round_trip(tiny_model, tmp_path):
    tiny_model.save(tmp_path / "tfidf")
    reloaded = TfidfTagModel.load(tmp_path / "tfidf")
    titles = ["python file", "sql join"]
    assert reloaded.tags == tiny_model.tags and reloaded.threshold == tiny_model.threshold
    assert reloaded.description == tiny_model.description and reloaded.metrics == tiny_model.metrics
    np.testing.assert_allclose(reloaded.scores(titles), tiny_model.scores(titles))


def test_new_versions_never_overwrite(registry_dir):
    assert next_version_dir("tfidf", registry_dir).name == "v3"
    assert next_version_dir("transformer", registry_dir).name == "v1"


def test_production_ties_go_to_the_newest_version(tmp_path, tiny_model):
    for v in ("v1", "v2"):
        tiny_model.save(tmp_path / "tfidf" / v)
    assert ModelRegistry(tmp_path).production == {"tfidf": "v2"}


def test_at_most_max_extra_older_versions_stay_in_memory(tmp_path, tiny_model):
    """Online the API has 512 MB: loading another old version unloads the previous one, never production."""
    from conftest import make_tiny_model

    for v, val in [("v1", 0.9), ("v2", 0.5), ("v3", 0.4)]:
        make_tiny_model(val).save(tmp_path / "tfidf" / v)
    registry = ModelRegistry(tmp_path, max_extra=1)
    registry.load_production()
    registry.get("tfidf", "v2")
    registry.get("tfidf", "v3")
    loaded = {v for v, info in registry.describe()["tfidf"]["versions"].items() if info["loaded"]}
    assert loaded == {"v1", "v3"}


SAVED = any(MODELS_DIR.glob("*/v*/meta.json"))


@pytest.mark.skipif(not SAVED, reason="run src/train.py (and src/compress.py) first")
def test_saved_versions_load_and_predict():
    registry = ModelRegistry()
    for name, versions in registry.versions.items():
        for version in versions:
            result = registry.get(name, version).predict(["How to merge two dictionaries in Python?"], k=5)[0]
            assert len(result["top_k"]) == 5 and result["tags"], (name, version)


def test_api_does_not_need_pytorch():
    """The deployed API image has no PyTorch (512 MB of RAM): api.py and models.py must not import it."""
    code = ("import sys, api, models; models.ModelRegistry().load_production(); "
            "assert not {'torch', 'transformers'} & set(sys.modules), 'PyTorch was imported'")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


@pytest.mark.skipif(not (MODELS_DIR / "transformer").is_dir(), reason="run src/compress.py first")
def test_transformer_in_production_is_compressed_and_meets_the_criterion():
    registry = ModelRegistry()
    production = registry.get("transformer")
    assert isinstance(production, OnnxTagModel)
    assert production.metrics["test_precision@1"] >= 0.70  # success criterion fixed in the POC
    assert production.predict(["How to merge two dictionaries in Python?"])[0]["tags"][0] == "python"
