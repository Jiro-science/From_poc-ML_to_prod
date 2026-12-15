from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import create_app

UI = str(Path(__file__).resolve().parents[1] / "src" / "ui.py")


@pytest.fixture
def api_backend(monkeypatch, tiny_model):
    """Route the UI's HTTP calls to an in-memory API serving the tiny model."""
    with TestClient(create_app({"tfidf": tiny_model})) as client:
        def fake_request(method, url, timeout=None, **kwargs):
            return client.request(method, url.replace("http://127.0.0.1:8000", ""), **kwargs)
        monkeypatch.setattr(httpx, "request", fake_request)
        yield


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


def test_ui_reports_api_down(monkeypatch):
    def down(*args, **kwargs):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "request", down)
    at = AppTest.from_file(UI, default_timeout=30).run()
    assert "ne répond pas" in at.error[0].value
