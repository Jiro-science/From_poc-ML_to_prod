"""Acceptance tests of the deployed services (Render), through HTTP only:

    API_URL=https://... UI_URL=https://... pytest -m acceptance

Skipped when API_URL is not set. The first request waits for the free services to wake up.
"""
import os
import re
import time

import httpx
import pytest

API_URL = os.environ.get("API_URL", "").rstrip("/")
UI_URL = os.environ.get("UI_URL", "").rstrip("/")
MODEL_REPO = os.environ.get("MODEL_REPO", "Jiro-science/stackoverflow-tagger")
pytestmark = [pytest.mark.acceptance, pytest.mark.skipif(not API_URL, reason="API_URL is not set")]


def wait_until_up(url: str, timeout: float = 300) -> httpx.Response:
    deadline = time.time() + timeout
    while True:
        try:
            response = httpx.get(url, timeout=60)
            if response.status_code == 200:
                return response
            problem = f"HTTP {response.status_code}"
        except httpx.HTTPError as e:
            problem = repr(e)
        assert time.time() < deadline, f"{url} is not up after {timeout:.0f}s: {problem}"
        time.sleep(5)


@pytest.fixture(scope="module")
def api():
    wait_until_up(f"{API_URL}/health")
    with httpx.Client(base_url=API_URL, timeout=300) as client:
        yield client


def test_health(api):
    health = api.get("/health").json()
    assert health["status"] == "ok" and health["default"] in health["models"]
    assert health["sync"]["rejected"] == {}


@pytest.mark.skipif(not os.environ.get("EXPECTED_COMMIT"), reason="EXPECTED_COMMIT is not set")
def test_the_expected_code_is_online(api):
    assert api.get("/health").json()["commit"] == os.environ["EXPECTED_COMMIT"]


def test_every_published_version_is_served(api):
    """The versions online are the ones on the Hugging Face Hub, whatever the image was built with."""
    refresh = api.post("/v1/models/refresh", headers={"X-API-Key": os.environ.get("ADMIN_KEY", "")})
    if refresh.status_code == 401:  # protected: the API does it by itself, at the latest 5 minutes after its start
        deadline = time.time() + 420
        while not api.get("/health").json()["sync"]["last_refresh"] and time.time() < deadline:
            time.sleep(10)
    else:
        assert refresh.status_code == 200
    sync = api.get("/health").json()["sync"]
    assert sync["last_refresh"] and sync["error"] is None
    files = httpx.get(f"https://huggingface.co/api/models/{MODEL_REPO}", timeout=60).json()["siblings"]
    published = {m[1] for f in files if (m := re.fullmatch(r"([\w-]+/v\d+)/meta\.json", f["rfilename"]))}
    models = api.get("/v1/models").json()["models"]
    assert {f"{name}/{v}" for name, info in models.items() for v in info["versions"]} == published


def test_every_production_model_predicts(api):
    r = api.post("/v1/predict/compare", json={"title": "How to merge two dictionaries in Python?"})
    assert r.status_code == 200
    for prediction in r.json()["predictions"]:
        assert prediction["tags"][0] == "python", prediction


def test_every_version_predicts(api):
    """Loads the versions one after the other: the API must stay within its memory limit."""
    for name, info in api.get("/v1/models").json()["models"].items():
        for version in [*info["versions"], info["production"]]:
            r = api.post("/v1/predict", json={"title": "sql join"}, params={"model": name, "version": version})
            assert r.status_code == 200 and r.json()["version"] == version, (name, version, r.text[:300])


def test_cutoff(api):
    tags = lambda t: api.post("/v1/predict", json={"title": "sql join"}, params={"threshold": t}).json()["tags"]
    assert len(tags(0)) > len(tags(1)) == 1


def test_accuracy_meets_the_criterion(api):
    metrics = api.get("/v1/metrics").json()
    default = api.get("/health").json()["default"]
    production = next(v for v in metrics["versions"] if v["production"] and v["model"] == default)
    assert production["metrics"]["test_precision@1"] >= metrics["success_criterion"]["minimum"]


@pytest.mark.skipif(not UI_URL, reason="UI_URL is not set")
def test_interface_is_up():
    assert wait_until_up(f"{UI_URL}/_stcore/health").text.strip() == "ok"


def test_memory_stays_under_the_limit(api):
    """Measured by the service itself, after every version has been loaded (None outside a container)."""
    memory = api.get("/v1/monitoring").json()["memory"]
    print(memory)
    if memory["peak_mb"] and memory["limit_mb"]:
        assert memory["peak_mb"] <= memory["limit_mb"]
