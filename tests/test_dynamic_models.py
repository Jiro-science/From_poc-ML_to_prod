"""New versions are tested, then served, while the API runs: no rebuild, no restart."""
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import TAGS, make_tiny_model
from fastapi.testclient import TestClient

import models
from api import create_app
from checks import CheckFailed, smoke_test
from models import ModelRegistry, OnnxTagModel
from quality import quality_test


@pytest.fixture
def live(tmp_path):
    """An API serving tfidf v1 (val P@1 0.6), and its models directory."""
    root = tmp_path / "models"
    make_tiny_model(0.6).save(root / "tfidf" / "v1")
    with TestClient(create_app(ModelRegistry(root), feedback_path=tmp_path / "f.jsonl")) as client:
        yield client, root


def answering_version(client):
    return client.post("/v1/predict", json={"title": "sql join"}).json()["version"]


def test_a_better_version_goes_to_production(live):
    client, root = live
    make_tiny_model(0.8).save(root / "tfidf" / "v2")
    assert answering_version(client) == "v1"
    assert client.post("/v1/models/refresh").json()["added"] == ["tfidf/v2"]
    assert answering_version(client) == "v2"


def test_a_worse_version_is_available_but_not_in_production(live):
    client, root = live
    make_tiny_model(0.5).save(root / "tfidf" / "v2")
    client.post("/v1/models/refresh")
    card = client.get("/v1/models/tfidf").json()
    assert card["production"] == "v1" and card["versions"]["v2"]["tests"] == "passed"


def test_a_new_model_needs_no_code_change(live):
    client, root = live
    make_tiny_model(0.9).save(root / "fasttext" / "v1")
    client.post("/v1/models/refresh")
    body = client.post("/v1/predict", json={"title": "sql join"}).json()
    assert body["model"] == "fasttext"  # best on validation: it is now the default


def test_the_documentation_follows_the_models(live):
    """/docs: menus and examples list what is served now, and the examples work as they are."""
    client, root = live

    def menus():
        schema = client.get("/openapi.json").json()
        parameters = {p["name"]: p["schema"].get("enum") for p in schema["paths"]["/v1/predict"]["post"]["parameters"]}
        return schema, parameters["model"], parameters["version"]

    assert menus()[1:] == (["tfidf"], ["v1"])
    make_tiny_model(0.9).save(root / "fasttext" / "v1")
    make_tiny_model(0.5).save(root / "tfidf" / "v2")
    client.post("/v1/models/refresh")
    schema, names, versions = menus()
    assert (names, versions) == (["fasttext", "tfidf"], ["v1", "v2"])
    assert schema["paths"]["/v1/models/{name}"]["get"]["parameters"][0]["schema"]["enum"] == names
    bodies = schema["components"]["schemas"]
    compared = client.post("/v1/predict/compare", json=bodies["Comparison"]["example"]).json()["predictions"]
    assert [r["model"] for r in compared] == names
    assert client.post("/v1/feedback", json=bodies["FeedbackIn"]["example"]).status_code == 201
    shutil.rmtree(root / "fasttext")
    client.post("/v1/models/refresh")
    assert menus()[1] == ["tfidf"]


@pytest.mark.parametrize("breakage", ["weights", "tags", "meta"])
def test_a_broken_version_is_rejected(live, breakage):
    client, root = live
    directory = root / "tfidf" / "v2"
    make_tiny_model(0.99).save(directory)
    if breakage == "weights":
        (directory / "model.joblib").write_bytes(b"not a model")
    elif breakage == "tags":  # 4 tags announced, the model scores 3
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        (directory / "meta.json").write_text(json.dumps({**meta, "tags": meta["tags"] + ["java"]}), encoding="utf-8")
    else:
        (directory / "meta.json").write_text("{", encoding="utf-8")
    result = client.post("/v1/models/refresh").json()
    assert result["rejected"] == ["tfidf/v2"] and result["added"] == []
    assert answering_version(client) == "v1"
    assert "tfidf/v2" in client.get("/health").json()["sync"]["rejected"]


def test_a_broken_production_version_falls_back_at_startup(tmp_path):
    make_tiny_model(0.6).save(tmp_path / "tfidf" / "v1")
    make_tiny_model(0.9).save(tmp_path / "tfidf" / "v2")
    (tmp_path / "tfidf" / "v2" / "model.joblib").write_bytes(b"not a model")
    registry = ModelRegistry(tmp_path)
    registry.load_production()
    assert registry.production == {"tfidf": "v1"}


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hugging Face Hub repository: a local directory."""
    root = tmp_path / "hub"
    make_tiny_model(0.6).save(root / "tfidf" / "v1")
    (root / "checkpoints" / "transformer").mkdir(parents=True)
    (root / "checkpoints" / "transformer" / "meta.json").write_text("{}")

    def fake_download(repo, file, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / file, target)

    monkeypatch.setattr(models, "hub_files", lambda repo: [f.relative_to(root).as_posix()
                                                           for f in root.rglob("*") if f.is_file()])
    monkeypatch.setattr(models, "hub_download", fake_download)
    return root


def test_release_then_rollback_on_the_hub(hub, tmp_path):
    registry = ModelRegistry(tmp_path / "models", repo="user/repo")
    assert registry.refresh()["added"] == ["tfidf/v1"]  # the checkpoint is not a version
    make_tiny_model(0.8).save(hub / "tfidf" / "v2")
    assert registry.refresh()["added"] == ["tfidf/v2"] and registry.production == {"tfidf": "v2"}
    shutil.rmtree(hub / "tfidf" / "v2")
    assert registry.refresh()["removed"] == ["tfidf/v2"] and registry.production == {"tfidf": "v1"}
    assert registry.refresh() == {"added": [], "removed": [], "rejected": []}


def test_a_failed_download_does_not_hold_back_the_other_models(hub, tmp_path, monkeypatch):
    for name in ("a-broken", "z-fine"):
        make_tiny_model(0.5).save(hub / name / "v1")
    download = models.hub_download

    def flaky(repo, file, target):
        if file == "a-broken/v1/model.joblib":
            raise OSError("connection lost")
        download(repo, file, target)

    monkeypatch.setattr(models, "hub_download", flaky)
    registry = ModelRegistry(tmp_path / "models", repo="user/repo")
    assert registry.refresh()["added"] == ["tfidf/v1", "z-fine/v1"]
    assert "a-broken/v1" in registry.status()["error"]
    monkeypatch.setattr(models, "hub_download", download)
    assert registry.refresh()["added"] == ["a-broken/v1"]  # tried again, and this time complete
    assert registry.status()["error"] is None


@pytest.mark.parametrize("metrics", [{"val_precision@1": "0.9"}, {"val_precision@1": None}, {"f1": float("nan")}, [1]])
def test_malformed_metrics_do_not_break_the_other_models(live, metrics):
    client, root = live
    make_tiny_model(0.9).save(root / "other" / "v1")
    path = root / "other" / "v1" / "meta.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "metrics": metrics}), encoding="utf-8")
    assert client.post("/v1/models/refresh").json()["rejected"] == ["other/v1"]
    assert list(client.get("/v1/models").json()["models"]) == ["tfidf"] and answering_version(client) == "v1"


def test_hub_unreachable_keeps_the_current_versions(hub, tmp_path, monkeypatch):
    registry = ModelRegistry(tmp_path / "models", repo="user/repo")
    registry.refresh()

    def down(repo):
        raise ConnectionError("no network")
    monkeypatch.setattr(models, "hub_files", down)
    registry.refresh()
    assert registry.production == {"tfidf": "v1"} and "no network" in registry.status()["error"]


def test_memory_budget_never_holds_two_big_versions(tmp_path):
    for v, val in (("v1", 0.5), ("v2", 0.9)):
        make_tiny_model(val).save(tmp_path / "tfidf" / v)
    size = sum(f.stat().st_size for f in (tmp_path / "tfidf" / "v1").iterdir()) / 2**20
    registry = ModelRegistry(tmp_path, max_mb=1.5 * size)
    registry.load_production()
    for version in ("v1", "v2", "v1"):
        registry.get("tfidf", version)
        loaded = {v for v, info in registry.describe()["tfidf"]["versions"].items() if info["loaded"]}
        assert loaded == {version}


def test_smoke_test_catches_bad_scores(tiny_model):
    smoke_test(tiny_model)

    class Broken(type(tiny_model)):
        def scores(self, titles):
            return np.full((len(titles), len(self.tags)), np.nan)
    with pytest.raises(CheckFailed, match="finite"):
        smoke_test(Broken(None, tiny_model.tags, 0.5))


def test_quality_test_catches_wrong_metrics():
    data = (["sql join two tables", "python list"], np.array([[0, 0, 1], [1, 0, 0]]))
    assert quality_test(make_tiny_model(1.0), data, data, TAGS)["test_precision@1"] == 1.0
    with pytest.raises(CheckFailed, match="announced"):
        quality_test(make_tiny_model(0.5), data, data, TAGS)


@pytest.mark.parametrize("names", [["input_ids", "attention_mask"], ["input_ids", "attention_mask", "token_type_ids"]])
def test_any_onnx_text_classifier_can_be_served(names):
    """MPNet has two inputs, BERT three: the API adapts to the model."""
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name=n) for n in names]
        def run(self, outputs, feeds):
            assert sorted(feeds) == sorted(names)
            return [np.zeros((len(feeds["input_ids"]), 2), dtype=np.float32)]

    encoding = SimpleNamespace(ids=[1, 2], attention_mask=[1, 1], type_ids=[0, 0])
    tokenizer = SimpleNamespace(encode_batch=lambda titles: [encoding for _ in titles])
    assert OnnxTagModel(Session(), tokenizer, ["a", "b"], 0.5).scores(["x", "y"]).tolist() == [[.5, .5], [.5, .5]]
