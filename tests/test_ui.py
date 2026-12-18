from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from conftest import make_tiny_model

UI = str(Path(__file__).resolve().parents[1] / "src" / "ui.py")


@pytest.fixture
def api_backend(monkeypatch, client):
    """Route the UI's HTTP calls to an in-memory API serving the tiny models (tfidf v1 in production, v2)."""
    def fake_request(method, url, timeout=None, **kwargs):
        return client.request(method, url.replace("http://127.0.0.1:8000", ""), **kwargs)
    monkeypatch.setattr(httpx, "request", fake_request)
    return client


def test_ui_suggests_tags_for_a_question(api_backend):
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert not at.exception
    assert at.radio[0].options == ["TF-IDF + régression logistique"]
    at.text_input[0].input("python read csv file")
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any('chip top">python<' in m.value for m in at.markdown)  # first suggested-tag chip


def test_ui_example_button_fills_and_predicts(api_backend):
    at = AppTest.from_file(UI, default_timeout=30).run()
    example = next(b for b in at.button if "SQL Server" in b.label)
    example.click().run()
    assert not at.exception and not at.error
    assert at.text_input[0].value == example.label
    assert any('chip top">sql<' in m.value for m in at.markdown)


def test_ui_defaults_to_production_and_can_use_an_older_version(api_backend):
    at = AppTest.from_file(UI, default_timeout=30).run()
    version = at.selectbox[0]
    assert version.value == "v1" and version.options[1].startswith("v1 — production")  # newest first
    at.text_input[0].input("sql join two tables")
    at.button[0].click().run()
    assert any("Version v1" in m.value for m in at.markdown)
    at.selectbox[0].select("v2").run()
    assert "la production reste **v1**" in at.info[0].value
    at.button[0].click().run()
    assert not at.exception and any("Version v2" in m.value for m in at.markdown)


def test_ui_reports_api_down(monkeypatch):
    def down(*args, **kwargs):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "request", down)
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert "ne répond pas" in at.error[0].value


def test_ui_cutoff_changes_the_suggested_tags(api_backend):
    at = AppTest.from_file(UI, default_timeout=30).run()
    cutoff = at.slider[0]
    assert "cut-off" in cutoff.label and cutoff.value == 0.5  # the version's own cut-off
    at.text_input[0].input("python read csv file")
    at.button[0].click().run()
    count = lambda: next(m.value for m in at.markdown if 'class="chips' in m.value).count('class="chip')
    before = count()
    at.slider[0].set_value(0.0).run()  # no click needed
    assert not at.exception and count() > before


def test_ui_shows_a_model_released_while_it_runs(api_backend, registry, tmp_path):
    """A new version and a completely new model appear without touching the interface."""
    registry.dir = tmp_path / "models"
    for path in ("tfidf/v1", "tfidf/v7", "fasttext/v1"):
        make_tiny_model(0.95 if path == "tfidf/v7" else 0.6).save(registry.dir / path)
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert at.selectbox[0].value == "v1"
    next(b for b in at.button if "nouvelles versions" in b.label).click().run()
    assert not at.exception
    assert any("tfidf/v7" in c.value for c in at.caption)
    assert at.selectbox[0].options[0].startswith("v7 — production")
    assert "fasttext" in at.radio[0].options


def test_ui_compares_models_and_sends_feedback(api_backend, registry):
    at = AppTest.from_file(UI, default_timeout=30).run()
    at.text_input[0].input("sql join two tables")
    at.button[0].click().run()
    next(b for b in at.button if "Oui" in b.label).click().run()
    assert not at.exception and any("enregistré" in c.value for c in at.caption)
    v1 = api_backend.get("/v1/metrics").json()["versions"][0]
    assert v1["feedback"] == {"count": 1, "useful_rate": 1.0}


def test_ui_holds_no_model_information():
    """Everything about the models comes from the API: none of their names, versions or scores in the code."""
    code = Path(UI).read_text(encoding="utf-8").lower()
    for word in ("tfidf", "tf-idf", "transformer", "mpnet", "0.70", "70 %", '"v1"', '"v2"'):
        assert word not in code, word
    assert "import models" not in code and "from models" not in code


def test_ui_tells_the_effect_of_the_cutoff(api_backend, registry, monkeypatch):
    rows = [{"threshold": t, "precision": p, "recall": q} for t, p, q in ((0.5, 0.8, 0.6), (0.1, 0.4, 0.9))]
    monkeypatch.setattr(registry, "cutoffs", lambda name, version: {"measured_on": "validation", "rows": rows})
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert any("**80%**" in c.value and "**60%**" in c.value for c in at.caption)
    at.slider[0].set_value(0.12).run()
    assert not at.exception and any("**40%**" in c.value for c in at.caption)
