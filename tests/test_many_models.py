"""Thirty models instead of two: same routes, same code, bounded memory."""
import httpx
import pytest
from conftest import make_tiny_model
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import models
from api import MAX_COMPARED, create_app
from models import ModelRegistry
from test_ui import UI

N = 30
NAMES = [f"model-{i:02d}" for i in range(N)]
BEST = "model-07"  # neither the first nor the last by name


@pytest.fixture(scope="module")
def thirty(tmp_path_factory):
    root = tmp_path_factory.mktemp("thirty")
    for i, name in enumerate(NAMES):
        make_tiny_model(0.95 if name == BEST else 0.5 + i / 100).save(root / name / "v1")
    return root


@pytest.fixture
def loads(monkeypatch):
    """The versions read from disk, in order."""
    calls, load = [], models.load_model
    monkeypatch.setattr(models, "load_model", lambda d: calls.append(d.parent.name) or load(d))
    return calls


@pytest.fixture
def small_memory(thirty):
    """Room for about 3 of the 30 models."""
    size = sum(f.stat().st_size for f in (thirty / BEST).rglob("*") if f.is_file()) / 2**20
    return ModelRegistry(thirty, max_mb=3.5 * size)


@pytest.fixture
def client(small_memory, tmp_path):
    with TestClient(create_app(small_memory, feedback_path=tmp_path / "f.jsonl", rate_limit=0)) as c:
        yield c


def test_every_route_works_for_every_model(client, small_memory):
    assert list(client.get("/v1/models").json()["models"])[0] == BEST
    assert len(client.get("/v1/metrics").json()["versions"]) == N
    for name in NAMES:
        query = {"model": name}
        assert client.get(f"/v1/models/{name}").json()["production"] == "v1"
        assert client.get(f"/v1/models/{name}/cutoffs").status_code == 200
        assert client.get("/v1/tags", params=query).json()["model"] == name
        one = client.post("/v1/predict", params=query, json={"title": "sql join"}).json()
        assert (one["model"], one["version"]) == (name, "v1")
        file = {"file": ("q.txt", b"sql join\npython list")}
        assert client.post("/v1/predict/batch", params=query, files=file).json()["model"] == name
        entry = {"title": "sql join", "model": name, "version": "v1", "useful": True}
        assert client.post("/v1/feedback", json=entry).status_code == 201
        assert len(small_memory._loaded) <= 3
    assert len(client.get("/v1/monitoring").json()["drift"]) == N


def test_the_default_model_stays_in_memory(client, small_memory):
    assert client.post("/v1/predict", json={"title": "sql join"}).json()["model"] == BEST
    assert (BEST, "v1") in small_memory._loaded


def test_a_refresh_without_news_loads_nothing(small_memory, loads):
    small_memory.load_production()
    assert sorted(loads) == NAMES  # each one tested once
    loads.clear()
    small_memory.refresh()
    assert loads == []


def test_the_api_answers_before_testing_the_other_models(thirty, loads):
    ModelRegistry(thirty).load_default()
    assert loads == [BEST]


def test_compare_without_candidates_takes_the_best_models(client):
    results = client.post("/v1/predict/compare", json={"title": "sql join"}).json()["predictions"]
    assert [r["model"] for r in results] == [BEST, *NAMES[:-MAX_COMPARED:-1]]


def test_the_interface_with_thirty_models(client, monkeypatch):
    monkeypatch.setattr(httpx, "request", lambda method, url, timeout=None, **kw: client.request(
        method, url.replace("http://127.0.0.1:8000", ""), **kw))
    at = AppTest.from_file(UI, default_timeout=60).run()
    assert not at.exception and not at.radio
    assert len(at.selectbox[0].options) == N and at.selectbox[0].value == BEST  # a menu, not 30 buttons
    at.toggle[0].set_value(True).run()
    at.multiselect[0].set_value(["model-02"])
    at.text_input[0].input("sql join two tables")
    at.button[0].click().run()
    assert not at.exception and not at.error
    titles = [m.value for m in at.markdown if m.value.startswith("#### model")]
    assert titles == [f"#### {BEST} · v1", "#### model-02 · v1"]
