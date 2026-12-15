"""REST API: suggest StackOverflow tags for one question title, or for a file of titles.

    uvicorn api:app --app-dir src --reload      # then open http://127.0.0.1:8000/docs

Every model has versions (models/<name>/v<N>/): by default the production version answers (the best one on
the validation set); `?version=v1` asks an older one, for comparison, without changing production.
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from models import ModelRegistry, TagModel

MAX_BATCH = 5000
ModelName = Literal["transformer", "tfidf"]
VersionParam = Query(None, pattern=r"^v\d+$", description="Version, e.g. v1 (default: the production version)")


class Question(BaseModel):
    title: str = Field(..., min_length=1, max_length=300, examples=["How to merge two dictionaries in Python?"])


class ScoredTag(BaseModel):
    tag: str
    score: float


class Prediction(BaseModel):
    title: str
    tags: list[str] = Field(description="Suggested tags: score above the model's threshold (always at least one)")
    top_k: list[ScoredTag] = Field(description="The k best-scored tags")


class SinglePrediction(Prediction):
    model: str
    version: str


class BatchPrediction(BaseModel):
    model: str
    version: str
    count: int
    predictions: list[Prediction]


def read_titles(filename: str, content: bytes) -> list[str]:
    """Titles from a .csv (a `title` column) or a .txt (one title per line)."""
    name = (filename or "").lower()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(400, "The file must be UTF-8 encoded")
    if name.endswith(".csv"):
        try:
            frame = pd.read_csv(io.StringIO(text), keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            raise HTTPException(400, "Could not read the CSV file")
        if "title" not in frame.columns:
            raise HTTPException(400, f"The CSV needs a 'title' column (found: {list(frame.columns)})")
        titles = frame["title"].astype(str).tolist()
    elif name.endswith(".txt"):
        titles = text.splitlines()
    else:
        raise HTTPException(400, "Upload a .csv (with a 'title' column) or a .txt (one title per line)")
    titles = [t.strip() for t in titles if t.strip()]
    if not titles:
        raise HTTPException(400, "The file contains no title")
    if len(titles) > MAX_BATCH:
        raise HTTPException(413, f"At most {MAX_BATCH} titles per file (got {len(titles)})")
    return titles


def create_app(registry: ModelRegistry | None = None) -> FastAPI:
    """`registry` is injected by the tests; by default the versions saved in models/ are used."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = registry if registry is not None else ModelRegistry()
        app.state.registry.load_production()
        for name in app.state.registry.production:  # warm-up: the first call of a model is slow
            app.state.registry.get(name).predict(["warm-up"], k=1)
        yield

    app = FastAPI(title="StackOverflow tag suggester", version="1.0", lifespan=lifespan,
                  description="Suggests tags for a StackOverflow question from its title.")

    def get_model(name: str | None, version: str | None) -> tuple[TagModel, str]:
        models = app.state.registry
        if not models.versions:
            raise HTTPException(503, "No model available: run `python src/train.py` first")
        if name is None:  # default: the transformer if it is there
            name = "transformer" if "transformer" in models.versions else next(iter(models.versions))
        try:
            version = models.resolve(name, version)
        except KeyError as e:
            raise HTTPException(400, e.args[0])
        return models.get(name, version), version

    @app.get("/health")
    def health():
        """Status and every model: production version, all versions with their metrics."""
        return {"status": "ok", "models": app.state.registry.describe()}

    @app.post("/predict", response_model=SinglePrediction)
    def predict(question: Question, model: ModelName | None = None, version: str | None = VersionParam,
                k: int = Query(3, ge=1, le=20)):
        """Tags for a single question title."""
        tag_model, version = get_model(model, version)
        result = tag_model.predict([question.title], k=k)[0]
        return {"title": question.title, "model": tag_model.name, "version": version, **result}

    @app.post("/predict/batch", response_model=BatchPrediction)
    async def predict_batch(file: UploadFile = File(..., description=".csv with a 'title' column, or .txt"),
                            model: ModelName | None = None, version: str | None = VersionParam,
                            k: int = Query(3, ge=1, le=20)):
        """Tags for every title of an uploaded file."""
        tag_model, version = get_model(model, version)
        titles = read_titles(file.filename, await file.read())
        results = tag_model.predict(titles, k=k)
        return {"model": tag_model.name, "version": version, "count": len(titles),
                "predictions": [{"title": t, **r} for t, r in zip(titles, results)]}

    return app


app = create_app()
