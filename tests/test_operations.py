"""Running the service: drift, rate limit, admin key, feedback kept outside the server."""
import base64
import io
import json

import numpy as np
import pytest
from conftest import make_tiny_model
from fastapi.testclient import TestClient

import api
from api import FeedbackDataset, FeedbackStore, Monitor, RateLimiter, create_app
from quality import drift_reference

ENTRY = {"model": "tfidf", "version": "v1", "useful": True, "title": "été"}


def results(scores):
    return [{"top_k": [{"tag": "sql", "score": s}]} for s in scores]


def test_drift_is_detected_only_when_the_scores_change():
    rng = np.random.default_rng(0)
    reference = drift_reference(rng.beta(5, 2, size=(600, 1)))
    assert sum(reference["expected"]) == pytest.approx(1, abs=0.01)

    def status(scores):
        monitor = Monitor()
        monitor.record_scores("tfidf", "v1", results(scores))
        return monitor.drift(lambda name, version: reference)[0]["status"]
    assert status(rng.beta(5, 2, size=300)) == "ok"
    assert status(rng.beta(2, 5, size=300)) == "alert"
    assert status(rng.beta(2, 5, size=50)) == "not_enough_data"


def test_monitoring_reports_drift_per_version(client):
    client.post("/v1/predict/batch", files={"file": ("q.txt", "sql join\npython file\n")})
    assert client.get("/v1/monitoring").json()["drift"] == [
        {"model": "tfidf", "version": "v1", "titles": 2, "psi": None, "status": "no_reference"}]


def test_rate_limiter_window():
    limiter = RateLimiter(2)
    assert [limiter.allow("a", t) for t in (0, 1, 2)] == [True, True, False]
    assert limiter.allow("b", 2) and limiter.allow("a", 60.5)  # another client; the first call is a minute old
    assert all(RateLimiter(0).allow("a", 0) for _ in range(1000))


def test_too_many_requests(registry, tmp_path):
    with TestClient(create_app(registry, tmp_path / "f.jsonl", rate_limit=2)) as client:
        codes = [client.post("/v1/predict", json={"title": "sql"}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert client.get("/health").status_code == 200  # reading is never limited


def test_refresh_needs_the_admin_key(registry, tmp_path):
    with TestClient(create_app(registry, tmp_path / "f.jsonl", admin_key="secret")) as client:
        assert client.post("/v1/models/refresh").status_code == 401
        assert client.post("/v1/models/refresh", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/v1/models/refresh", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.post("/v1/predict", json={"title": "sql"}).status_code == 200  # predictions stay public


class FakeDataset:
    def __init__(self, stored=()):
        self.stored, self.down = list(stored), False

    def read(self):
        return list(self.stored)

    def write(self, entries):
        if self.down:
            raise ConnectionError
        self.stored += entries


def test_feedback_survives_the_loss_of_the_disk(tmp_path):
    dataset = FakeDataset()
    first = FeedbackStore(tmp_path / "1.jsonl", dataset)
    first.add(ENTRY)
    dataset.down = True
    first.sync()
    assert dataset.stored == []
    dataset.down = False
    first.sync()
    first.sync()
    assert dataset.stored == [ENTRY]  # sent once, after the failure
    restarted = FeedbackStore(tmp_path / "2.jsonl", dataset)  # new server, empty disk
    restarted.sync()
    assert restarted.summary("tfidf", "v1")["count"] == 1


def test_feedback_is_sent_when_the_api_stops(registry, tmp_path):
    dataset = FakeDataset()
    with TestClient(create_app(registry, tmp_path / "f.jsonl", feedback_dataset=dataset)) as client:
        client.post("/v1/feedback", json=ENTRY)
    assert [e["title"] for e in dataset.stored] == ["été"]


def test_dataset_request(monkeypatch):
    sent = []
    monkeypatch.setattr(api.urllib.request, "urlopen", lambda request, timeout: sent.append(request) or io.BytesIO())
    FeedbackDataset("user/feedback", "token").write([ENTRY])
    header, file = (json.loads(line) for line in sent[0].data.decode().splitlines())
    assert header["key"] == "header" and file["value"]["path"].startswith("feedback/")
    assert json.loads(base64.b64decode(file["value"]["content"])) == ENTRY


def test_import_writes_the_drift_reference(tmp_path):
    import joblib
    from conftest import TAGS
    from test_formats import import_model

    joblib.dump(make_tiny_model().pipeline, tmp_path / "m.joblib")
    out = import_model(tmp_path / "m.joblib", "other", tmp_path / "models", TAGS)
    assert json.loads((out / "reference.json").read_text())["edges"]
