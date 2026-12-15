"""REST API: suggest StackOverflow tags for one question title, or for a file of titles.

    uvicorn api:app --app-dir src --reload      # then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from models import TagModel, load_models

MAX_BATCH = 5000
ModelName = Literal["transformer", "tfidf"]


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


class BatchPrediction(BaseModel):
    model: str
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


def create_app(models: dict[str, TagModel] | None = None) -> FastAPI:
    """`models` is injected by the tests; by default the saved models are loaded from models/ at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.models = models if models is not None else load_models()
        for model in app.state.models.values():  # warm-up: the first PyTorch call is slow (~30 s on CPU)
            model.predict(["warm-up"], k=1)
        yield

    app = FastAPI(title="StackOverflow tag suggester", version="1.0", lifespan=lifespan,
                  description="Suggests tags for a StackOverflow question from its title.")

    def get_model(name: str | None) -> TagModel:
        available = app.state.models
        if not available:
            raise HTTPException(503, "No model loaded: run `python src/train.py` first")
        if name is None:  # default: the transformer if it is there
            name = "transformer" if "transformer" in available else next(iter(available))
        if name not in available:
            raise HTTPException(400, f"Model '{name}' is not loaded (available: {sorted(available)})")
        return available[name]

    @app.get("/health")
    def health():
        return {"status": "ok", "models": {n: {"threshold": m.threshold, "metrics": m.metrics}
                                           for n, m in app.state.models.items()}}

    @app.post("/predict", response_model=SinglePrediction)
    def predict(question: Question, model: ModelName | None = None, k: int = Query(3, ge=1, le=20)):
        """Tags for a single question title."""
        tag_model = get_model(model)
        result = tag_model.predict([question.title], k=k)[0]
        return {"title": question.title, "model": tag_model.name, **result}

    @app.post("/predict/batch", response_model=BatchPrediction)
    async def predict_batch(file: UploadFile = File(..., description=".csv with a 'title' column, or .txt"),
                            model: ModelName | None = None, k: int = Query(3, ge=1, le=20)):
        """Tags for every title of an uploaded file."""
        tag_model = get_model(model)
        titles = read_titles(file.filename, await file.read())
        results = tag_model.predict(titles, k=k)
        return {"model": tag_model.name, "count": len(titles),
                "predictions": [{"title": t, **r} for t, r in zip(titles, results)]}

    return app


app = create_app()
