import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import create_app
from models import ModelRegistry, TfidfTagModel, next_version_dir

ROOT = Path(__file__).resolve().parents[1]


def test_health_lists_versions_and_production(client):
    r = client.get("/health")
    assert r.status_code == 200
    tfidf = r.json()["models"]["tfidf"]
    assert tfidf["production"] == "v1"  # best on validation, although v2 is newer
    assert list(tfidf["versions"]) == ["v1", "v2"]
    assert tfidf["versions"]["v1"]["loaded"] and not tfidf["versions"]["v2"]["loaded"]  # v2: loaded on demand
    assert tfidf["versions"]["v2"]["description"] == "newer, worse"


def test_production_version_answers_by_default(client):
    assert client.post("/v1/predict", json={"title": "sql join"}).json()["version"] == "v1"


def test_an_older_version_can_be_asked_without_changing_production(client):
    r = client.post("/v1/predict", json={"title": "sql join"}, params={"version": "v2"})
    assert r.status_code == 200 and r.json()["version"] == "v2"
    health = client.get("/health").json()["models"]["tfidf"]
    assert health["production"] == "v1" and health["versions"]["v2"]["loaded"]
    batch = client.post("/v1/predict/batch", params={"version": "v2"}, files={"file": ("q.txt", "sql join\n")})
    assert batch.json()["version"] == "v2"


def test_unknown_or_invalid_version(client):
    r = client.post("/v1/predict", json={"title": "sql"}, params={"version": "v9"})
    assert r.status_code == 400 and "does not exist" in r.json()["detail"]
    assert client.post("/v1/predict", json={"title": "sql"}, params={"version": "latest"}).status_code == 422


def test_predict_single_question(client):
    r = client.post("/v1/predict", json={"title": "python read csv file"}, params={"k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "tfidf"
    assert body["tags"][0] == "python"
    assert [t["tag"] for t in body["top_k"]][0] == "python"
    assert len(body["top_k"]) == 2
    scores = [t["score"] for t in body["top_k"]]
    assert scores == sorted(scores, reverse=True)


def test_predict_always_returns_at_least_one_tag(client):
    body = client.post("/v1/predict", json={"title": "zzz qqq"}).json()
    assert len(body["tags"]) >= 1


@pytest.mark.parametrize("payload", [{"title": ""}, {}, {"title": "x" * 301}])
def test_predict_rejects_invalid_title(client, payload):
    assert client.post("/v1/predict", json=payload).status_code == 422


def test_predict_unknown_or_unloaded_model(client):
    assert client.post("/v1/predict", json={"title": "sql"}, params={"model": "gpt"}).status_code == 400
    r = client.post("/v1/predict", json={"title": "sql"}, params={"model": "transformer"})
    assert r.status_code == 400 and "does not exist" in r.json()["detail"]


def test_batch_csv(client):
    csv = "id,title\n1,sql join two tables\n2,javascript promise\n3,\n"
    r = client.post("/v1/predict/batch", files={"file": ("questions.csv", csv, "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2  # empty title skipped
    assert [p["tags"][0] for p in body["predictions"]] == ["sql", "javascript"]


def test_batch_txt(client):
    txt = "python list comprehension\n\nsql group by\n"
    r = client.post("/v1/predict/batch", files={"file": ("questions.txt", txt, "text/plain")}, params={"k": 1})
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
    r = client.post("/v1/predict/batch", files={"file": (name, content)})
    assert r.status_code == 400
    assert expected in r.json()["detail"]


def test_no_model_returns_503(tmp_path):
    with TestClient(create_app(ModelRegistry(tmp_path), feedback_path=tmp_path / "f.jsonl")) as c:
        assert c.get("/health").json()["status"] == "no_model"
        assert c.post("/v1/predict", json={"title": "sql"}).status_code == 503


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


def test_deployed_files_are_enough_and_hold_no_training_code(registry_dir, tmp_path):
    """Run the API with only the files that docker/api.Dockerfile copies: it answers, without PyTorch."""
    dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    files = re.search(r"^COPY (src/.*) src/$", dockerfile, flags=re.M)[1].split()
    assert sorted(files) == ["src/api.py", "src/checks.py", "src/models.py"]
    (tmp_path / "src").mkdir()
    for file in files:
        shutil.copy(ROOT / file, tmp_path / "src")
    shutil.copytree(registry_dir, tmp_path / "models")
    code = ("import sys; from fastapi.testclient import TestClient; import api\n"
            "with TestClient(api.create_app(api.ModelRegistry())) as client:\n"
            "    r = client.post('/v1/predict', json={'title': 'sql join'}); assert r.json()['tags'] == ['sql'], r.text\n"
            "assert not {'torch', 'transformers', 'tagging', 'tfidf'} & set(sys.modules), 'training code imported'")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MODEL_REPO")}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "src", env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-800:]


# --- /v1 routes

def test_documented_routes(client):
    paths = set(client.get("/openapi.json").json()["paths"])
    assert paths == {"/health", "/v1/predict", "/v1/predict/compare", "/v1/predict/batch", "/v1/models",
                     "/v1/models/refresh", "/v1/models/{name}", "/v1/models/{name}/cutoffs", "/v1/monitoring", "/v1/metrics", "/v1/tags", "/v1/examples",
                     "/v1/feedback"}


def test_previous_routes_still_answer(client):
    assert client.post("/predict", json={"title": "sql join"}).status_code == 200
    assert client.post("/predict/batch", files={"file": ("q.txt", "sql join\n")}).status_code == 200


def test_cutoff_can_be_set_per_request(client):
    def tags(**params):
        body = client.post("/v1/predict", json={"title": "sql join"}, params=params).json()
        return body["threshold"], body["tags"]
    assert tags()[0] == 0.5  # the version's own cut-off
    assert tags(threshold=0) == (0, client.post("/v1/predict", json={"title": "sql join"},
                                                params={"threshold": 0}).json()["tags"])
    assert len(tags(threshold=0)[1]) == 3 and len(tags(threshold=1)[1]) == 1  # all tags / only the best one
    batch = client.post("/v1/predict/batch", params={"threshold": 0}, files={"file": ("q.txt", "sql\n")}).json()
    assert batch["threshold"] == 0 and len(batch["predictions"][0]["tags"]) == 3
    assert client.post("/v1/predict", json={"title": "sql"}, params={"threshold": 1.5}).status_code == 422


def test_compare(client):
    default = client.post("/v1/predict/compare", json={"title": "sql join"}).json()
    assert [(p["model"], p["version"]) for p in default["predictions"]] == [("tfidf", "v1")]
    body = client.post("/v1/predict/compare", json={"title": "sql join", "candidates": [
        {"model": "tfidf", "version": "v1", "threshold": 0}, {"model": "tfidf", "version": "v2"}]}).json()
    assert [(p["version"], p["threshold"]) for p in body["predictions"]] == [("v1", 0), ("v2", 0.5)]
    unknown = client.post("/v1/predict/compare", json={"title": "sql", "candidates": [{"model": "gpt"}]})
    assert unknown.status_code == 400


def test_models_metrics_tags_examples(client):
    models = client.get("/v1/models").json()
    assert models["default"] == "tfidf" and list(models["models"]["tfidf"]["versions"]) == ["v1", "v2"]
    card = client.get("/v1/models/tfidf").json()
    assert card["production"] == "v1" and card["versions"]["v1"]["tests"] == "passed"
    assert client.get("/v1/models/gpt").status_code == 404
    metrics = client.get("/v1/metrics").json()
    assert metrics["success_criterion"]["minimum"] == 0.70
    assert [v["production"] for v in metrics["versions"]] == [True, False]
    assert client.get("/v1/tags").json()["tags"] == ["python", "javascript", "sql"]
    assert client.get("/v1/examples").json()["examples"]


def test_feedback_is_stored_and_counted(client, tmp_path):
    entry = {"title": "sql join", "model": "tfidf", "version": "v1", "useful": False, "correct_tags": ["sql"]}
    assert client.post("/v1/feedback", json=entry).status_code == 201
    assert '"correct_tags": ["sql"]' in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8")
    assert client.get("/v1/metrics").json()["versions"][0]["feedback"] == {"count": 1, "useful_rate": 0.0}
    assert client.post("/v1/feedback", json={**entry, "correct_tags": ["cobol"]}).status_code == 400
    assert client.post("/v1/feedback", json={**entry, "version": "v9"}).status_code == 400


def test_monitoring_counts_predictions_only(client):
    client.get("/health")
    for title in ("sql join", "python file"):
        client.post("/v1/predict", json={"title": title})
    body = client.get("/v1/monitoring").json()
    assert body["requests"] == 2 and body["errors"] == 0
    assert 0 < body["routes"]["/v1/predict"]["p50_ms"] <= body["routes"]["/v1/predict"]["p95_ms"]


def test_cutoffs_not_measured_or_unknown(client):
    assert client.get("/v1/models/tfidf/cutoffs").json()["rows"] == []
    assert client.get("/v1/models/gpt/cutoffs").status_code == 404
    assert client.get("/v1/models/tfidf/cutoffs", params={"version": "v9"}).status_code == 400
