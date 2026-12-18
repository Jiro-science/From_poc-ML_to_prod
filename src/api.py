"""REST API: suggest StackOverflow tags for one question title, or for a file of titles.

    uvicorn api:app --app-dir src --reload      # then open http://127.0.0.1:8000/docs

Nothing about the models is hard-coded here: names, versions, cut-offs and metrics come from the registry, which
picks up new versions while the API runs (every SYNC_INTERVAL seconds, or POST /v1/models/refresh).
By default the production version answers with its own cut-off; `?version=v1` and `?threshold=0.4` override them
for one request, without changing production.
"""
from __future__ import annotations

import base64
import copy
import hmac
import io
import json
import logging
import os
import threading
import time
import urllib.request
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from checks import CheckFailed
from models import SELECTION_METRIC, SUCCESS_CRITERION, ModelRegistry, TagModel, _now, version_number

log = logging.getLogger("uvicorn.error")
MAX_BATCH = 5000
MAX_COMPARED = 4  # models per comparison: each one may have to be loaded
FILE_TYPES = ["csv", "txt"]
MIN_DRIFT_TITLES = 100  # below, the distribution of the scores means nothing
DRIFT_ALERT = 0.25  # usual reading of the PSI: above 0.25, the distribution has clearly changed
# Shown by the interface, which holds no information of its own.
DEFINITIONS = {
    "precision@1": "Part des questions dont le tag classé n°1 est un vrai tag.",
    "micro_f1": "Équilibre entre tags justes et tags oubliés, tous tags confondus.",
    "threshold": "Un tag est suggéré quand son score atteint ce seuil (cut-off). Plus haut : moins de tags, plus sûrs. "
                 "Plus bas : plus de tags, moins sûrs. Le meilleur tag est toujours gardé. La valeur par défaut est "
                 "réglée sur la validation.",
    "production": "La production est la meilleure version sur la validation : une nouvelle version n'y passe que si "
                  "elle fait mieux (le test sert seulement à mesurer). Les autres restent utilisables pour comparer.",
    "drift": f"Dérive : les scores des titres reçus sont comparés à ceux de la validation (indice PSI, à partir de "
             f"{MIN_DRIFT_TITLES} titres). À partir de {DRIFT_ALERT}, les questions ne ressemblent plus à celles qui ont "
             "servi à régler le modèle.",
    "file": f"Un .csv avec une colonne title, ou un .txt avec un titre par ligne ({MAX_BATCH} titres maximum).",
}
MAX_FEEDBACK_BYTES = 10 * 2**20
FEEDBACK_PATH = Path(os.environ.get("FEEDBACK_PATH", Path(__file__).resolve().parents[1] / "feedback.jsonl"))
FEEDBACK_SYNC_SECONDS = 30
VERSION_PATTERN = r"^v\d+$"
EXAMPLES = [
    "How to merge two dictionaries in Python?",
    "jQuery click event not firing on dynamically added elements",
    "How do I join two tables in SQL Server?",
    "UITableView reload data not working on iPhone",
]
ModelParam = Query(None, description="Model name, see GET /v1/models (default: the best one on validation)")
VersionParam = Query(None, pattern=VERSION_PATTERN, description="Version, e.g. v1 (default: the production version)")
ThresholdParam = Query(None, ge=0, le=1, description="Cut-off: a tag is suggested when its score reaches it "
                                                     "(default: the cut-off tuned for this version)")
KParam = Query(3, ge=1, le=20, description="Number of best-scored tags to return")


class Question(BaseModel):
    title: str = Field(..., min_length=1, max_length=300, examples=[EXAMPLES[0]])


class Candidate(BaseModel):
    model: str
    version: str | None = Field(None, pattern=VERSION_PATTERN)
    threshold: float | None = Field(None, ge=0, le=1)


class Comparison(Question):
    candidates: list[Candidate] | None = Field(None, min_length=1, max_length=MAX_COMPARED, examples=[None],
                                               description=f"Default: the production version of the {MAX_COMPARED} best models")


class ScoredTag(BaseModel):
    tag: str
    score: float


class Prediction(BaseModel):
    title: str
    tags: list[str] = Field(description="Suggested tags: score above the cut-off (always at least one)")
    top_k: list[ScoredTag] = Field(description="The k best-scored tags")


class SinglePrediction(Prediction):
    model: str
    version: str
    threshold: float = Field(description="Cut-off used")


class ComparedPredictions(BaseModel):
    title: str
    predictions: list[SinglePrediction]


class BatchPrediction(BaseModel):
    model: str
    version: str
    threshold: float
    count: int
    predictions: list[Prediction]


class FeedbackIn(Question):
    model: str
    version: str = Field(pattern=VERSION_PATTERN)
    useful: bool = Field(description="Were the suggested tags right?")
    suggested_tags: list[str] = Field(default=[], max_length=50)
    correct_tags: list[str] = Field(default=[], max_length=10, description="The right tags, if the user gives them")


class FeedbackDataset:
    """Keeps the feedback in a (private) Hugging Face dataset: one new file per upload, nothing is rewritten.

    Standard library only, like the model synchronisation in models.py (memory).
    """

    def __init__(self, repo: str, token: str):
        self.repo, self.token = repo, token

    def _open(self, url: str, data: bytes | None = None):
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/x-ndjson"}
        return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=30)

    def read(self) -> list[dict]:
        with self._open(f"https://huggingface.co/api/datasets/{self.repo}") as response:
            files = [f["rfilename"] for f in json.load(response)["siblings"] if f["rfilename"].startswith("feedback/")]
        entries = []
        for file in files:
            with self._open(f"https://huggingface.co/datasets/{self.repo}/resolve/main/{file}") as response:
                entries += [json.loads(line) for line in response.read().decode("utf-8").splitlines()]
        return entries

    def write(self, entries: list[dict]) -> None:
        content = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries).encode("utf-8")
        name = f"feedback/{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:8]}.jsonl"
        lines = [{"key": "header", "value": {"summary": f"{len(entries)} feedback"}},
                 {"key": "file", "value": {"path": name, "encoding": "base64",
                                           "content": base64.b64encode(content).decode()}}]
        self._open(f"https://huggingface.co/api/datasets/{self.repo}/commit/main",
                   "\n".join(map(json.dumps, lines)).encode()).close()


class FeedbackStore:
    """One JSON line per feedback. The disk of a free Render service is erased at each restart, so the feedback is
    also sent to a dataset if there is one (`sync`, called in the background), and logged."""

    def __init__(self, path: Path, dataset: FeedbackDataset | None = None):
        self.path = Path(path)
        self.dataset = dataset
        self._pending: list[dict] = []
        self._restored = dataset is None
        self._lock = threading.Lock()
        self.counts: Counter = Counter()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                self._count(json.loads(line))

    def _count(self, entry: dict) -> None:
        self.counts[(entry["model"], entry["version"], entry["useful"])] += 1

    def add(self, entry: dict) -> None:
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            if self.path.exists() and self.path.stat().st_size > MAX_FEEDBACK_BYTES:
                raise HTTPException(507, "The feedback file is full")
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._count(entry)
            if self.dataset:
                self._pending.append(entry)
        log.info("feedback %s", line)

    def sync(self) -> None:
        """Count the feedback of the previous runs (once), then send the new one. A failure is tried again later."""
        if not self.dataset:
            return
        try:
            if not self._restored:
                previous = self.dataset.read()
                with self._lock:
                    for entry in previous:
                        self._count(entry)
                    self._restored = True
            with self._lock:
                batch = list(self._pending)
            if batch:
                self.dataset.write(batch)
                with self._lock:
                    del self._pending[:len(batch)]
        except Exception as e:  # never with the request, which would hold the token
            log.warning("feedback not synchronised: %s", type(e).__name__)

    def summary(self, model: str, version: str) -> dict:
        useful = self.counts[(model, version, True)]
        total = useful + self.counts[(model, version, False)]
        return {"count": total, "useful_rate": round(useful / total, 4) if total else None}


class Monitor:
    """Requests, errors and response times since the API started, and the memory it uses (Linux container)."""

    def __init__(self):
        self.started = time.time()
        self.requests: Counter = Counter()
        self.errors: Counter = Counter()
        self.latencies: dict[str, deque] = {}  # route -> last 500 response times, in ms
        self.best_scores: dict[tuple[str, str], deque] = {}  # version -> best scores of the last 500 titles

    def record(self, route: str, status: int, ms: float) -> None:
        self.requests[route] += 1
        if status >= 500:
            self.errors[route] += 1
        self.latencies.setdefault(route, deque(maxlen=500)).append(ms)

    def record_scores(self, model: str, version: str, results: list[dict]) -> None:
        self.best_scores.setdefault((model, version), deque(maxlen=500)).extend(
            r["top_k"][0]["score"] for r in results)

    def drift(self, reference_of) -> list[dict]:
        """Population stability index (PSI) of the best scores, production against validation, per version."""
        report = []
        for (model, version), scores in list(self.best_scores.items()):
            try:
                reference = reference_of(model, version)
            except KeyError:  # version removed since
                continue
            entry = {"model": model, "version": version, "titles": len(scores), "psi": None, "status": "not_enough_data"}
            if reference is None:
                entry["status"] = "no_reference"
            elif len(scores) >= MIN_DRIFT_TITLES:
                bands = np.searchsorted(reference["edges"], list(scores), side="right")
                actual = np.bincount(bands, minlength=len(reference["expected"])) / len(bands)
                actual, expected = np.clip(actual, 1e-3, None), np.clip(reference["expected"], 1e-3, None)
                entry["psi"] = round(float(((actual - expected) * np.log(actual / expected)).sum()), 3)
                entry["status"] = "alert" if entry["psi"] >= DRIFT_ALERT else "ok"
            report.append(entry)
        return report

    @staticmethod
    def memory() -> dict:
        def read_mb(name: str) -> float | None:
            try:
                return round(int(Path("/sys/fs/cgroup", name).read_text()) / 2**20, 1)
            except (OSError, ValueError):  # not in a Linux container, or no limit ("max")
                return None
        try:  # used_mb also counts the file cache, which the system takes back when needed
            stat = dict(line.split() for line in Path("/sys/fs/cgroup/memory.stat").read_text().splitlines())
            process_mb = round(int(stat["anon"]) / 2**20, 1)
        except (OSError, KeyError, ValueError):
            process_mb = None
        return {"process_mb": process_mb, "used_mb": read_mb("memory.current"), "peak_mb": read_mb("memory.peak"),
                "limit_mb": read_mb("memory.max")}

    def summary(self) -> dict:
        return {"uptime_s": round(time.time() - self.started), "requests": sum(self.requests.values()),
                "errors": sum(self.errors.values()), "memory": self.memory(),
                "routes": {route: {"requests": self.requests[route], "errors": self.errors[route],
                                   "p50_ms": round(float(np.percentile(times, 50)), 1),
                                   "p95_ms": round(float(np.percentile(times, 95)), 1)}
                           for route, times in sorted(self.latencies.items())}}


class RateLimiter:
    """At most `limit` requests per minute and per client address (0: no limit)."""

    def __init__(self, limit: int):
        self.limit = limit
        self.calls: dict[str, deque] = {}

    def allow(self, client: str, now: float) -> bool:
        if not self.limit:
            return True
        if len(self.calls) > 10_000:  # forget the clients that left
            self.calls = {c: times for c, times in self.calls.items() if times[-1] > now - 60}
        times = self.calls.setdefault(client, deque())
        while times and times[0] <= now - 60:
            times.popleft()
        if len(times) >= self.limit:
            return False
        times.append(now)
        return True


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


def document_models(schema: dict, models: dict) -> dict:
    """Fill the OpenAPI schema with the models served: menus for `model` and `version`, examples that work."""
    names = list(models)  # best first
    versions = sorted({v for info in models.values() for v in info["versions"]}, key=version_number)
    served = "\n".join(f"- `{name}` ({info['label']}): {', '.join(info['versions'])}, production {info['production']}"
                       for name, info in models.items())
    schema["info"]["description"] += f"\n\n**Models served right now**, best first:\n{served}"
    for path in schema["paths"].values():
        for operation in path.values():
            for parameter in operation.get("parameters", []):
                if parameter["name"] in ("model", "name"):
                    parameter["schema"] = {"type": "string", "enum": names}
                elif parameter["name"] == "version":
                    parameter["schema"] = {"type": "string", "enum": versions}
    best = {"model": names[0], "version": models[names[0]]["production"]}
    bodies = schema["components"]["schemas"]
    bodies["Comparison"]["example"] = {"title": EXAMPLES[0], "candidates": [
        {"model": name, "version": models[name]["production"]} for name in names[:MAX_COMPARED]]}
    bodies["FeedbackIn"]["example"] = {"title": EXAMPLES[0], **best, "useful": True}
    return schema


def create_app(registry: ModelRegistry | None = None, feedback_path: Path | None = None,
               sync_interval: float | None = None, rate_limit: int | None = None,
               admin_key: str | None = None, feedback_dataset: FeedbackDataset | None = None) -> FastAPI:
    """The tests inject `registry` (no background refresh then); by default models/ and the MODEL_REPO Hub repo."""
    if sync_interval is None:
        sync_interval = float(os.environ.get("SYNC_INTERVAL", "300")) if registry is None else 0

    admin_key = os.environ.get("ADMIN_KEY", "") if admin_key is None else admin_key
    limiter = RateLimiter(int(os.environ.get("RATE_LIMIT", "300")) if rate_limit is None else rate_limit)
    if feedback_dataset is None and registry is None and os.environ.get("FEEDBACK_REPO") and os.environ.get("HF_TOKEN"):
        feedback_dataset = FeedbackDataset(os.environ["FEEDBACK_REPO"], os.environ["HF_TOKEN"])

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = registry if registry is not None else ModelRegistry(repo=os.environ.get("MODEL_REPO"))
        app.state.feedback = FeedbackStore(feedback_path or FEEDBACK_PATH, feedback_dataset)
        if sync_interval > 0:
            app.state.registry.load_default()  # tested, which also warms it up; the others follow in the background
        else:
            app.state.registry.load_production()
        stop = threading.Event()

        def keep_up_to_date():
            while True:
                try:
                    changes = app.state.registry.refresh()
                    if any(changes.values()):
                        log.info("models refreshed: %s", changes)
                except Exception:
                    log.exception("model refresh failed")
                if stop.wait(sync_interval):
                    return

        if sync_interval > 0:
            threading.Thread(target=keep_up_to_date, daemon=True, name="model-sync").start()

        def keep_feedback():
            while not stop.wait(FEEDBACK_SYNC_SECONDS):
                app.state.feedback.sync()

        if feedback_dataset:
            threading.Thread(target=keep_feedback, daemon=True, name="feedback-sync").start()
        yield
        stop.set()
        app.state.feedback.sync()  # what arrived since the last upload

    app = FastAPI(title="StackOverflow tag suggester", version="1.1", lifespan=lifespan,
                  description="Suggests tags for a StackOverflow question from its title.")

    monitor = app.state.monitor = Monitor()

    @app.middleware("http")
    async def measure(request: Request, call_next):
        start, status = time.perf_counter(), 500
        if request.method == "POST":
            # behind Render's proxy, the address of the client is in X-Forwarded-For
            forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            client = forwarded or (request.client.host if request.client else "?")
            if not limiter.allow(client, time.monotonic()):
                return JSONResponse({"detail": f"At most {limiter.limit} requests per minute"}, 429,
                                    headers={"Retry-After": "60"})
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = getattr(request.scope.get("route"), "path", "")
            if "/predict" in route:  # what users wait for; health checks would hide it
                monitor.record(route, status, 1000 * (time.perf_counter() - start))

    def get_model(name: str | None, version: str | None) -> tuple[TagModel, str]:
        models = app.state.registry
        name = name or models.default
        if name is None:
            raise HTTPException(503, "No model available: run `python src/train.py` first")
        try:
            version = models.resolve(name, version)
            return models.get(name, version), version
        except KeyError as e:
            raise HTTPException(400, e.args[0])
        except CheckFailed as e:
            raise HTTPException(503, str(e))

    def predict_title(title: str, model: str | None, version: str | None, threshold: float | None, k: int) -> dict:
        tag_model, version = get_model(model, version)
        threshold = tag_model.threshold if threshold is None else threshold
        results = tag_model.predict([title], k=k, threshold=threshold)
        monitor.record_scores(tag_model.name, version, results)
        return {"title": title, "model": tag_model.name, "version": version, "threshold": threshold, **results[0]}

    def describe_model(name: str) -> dict:
        models = app.state.registry.describe()
        if name not in models:
            raise HTTPException(404, f"Model '{name}' does not exist (available: {sorted(models)})")
        return models[name]

    @app.get("/health", tags=["Service"])
    def health():
        """Is the service up, and which models does it serve?"""
        models = app.state.registry
        return {"status": "ok" if models.versions else "no_model", "default": models.default,
                "models": models.describe(), "sync": models.status(),
                "commit": os.environ.get("RENDER_GIT_COMMIT")}  # which code is online

    # The unversioned routes are kept for existing clients, but hidden from the documentation.
    @app.post("/predict", response_model=SinglePrediction, include_in_schema=False)
    @app.post("/v1/predict", response_model=SinglePrediction, tags=["Prédiction"])
    def predict_one(question: Question, model: str | None = ModelParam, version: str | None = VersionParam,
                    threshold: float | None = ThresholdParam, k: int = KParam):
        """Tags for a single question title."""
        return predict_title(question.title, model, version, threshold, k)

    @app.post("/v1/predict/compare", response_model=ComparedPredictions, tags=["Prédiction"])
    def predict_compare(question: Comparison, k: int = KParam):
        """The same title given to several models or versions, each with its own cut-off."""
        candidates = question.candidates or [Candidate(model=name) for name in app.state.registry.ranking()[:MAX_COMPARED]]
        if not candidates:
            raise HTTPException(503, "No model available: run `python src/train.py` first")
        return {"title": question.title,
                "predictions": [predict_title(question.title, c.model, c.version, c.threshold, k)
                                for c in candidates]}

    @app.post("/predict/batch", response_model=BatchPrediction, include_in_schema=False)
    @app.post("/v1/predict/batch", response_model=BatchPrediction, tags=["Prédiction"])
    def predict_batch(file: UploadFile = File(..., description=".csv with a 'title' column, or .txt"),
                      model: str | None = ModelParam, version: str | None = VersionParam,
                      threshold: float | None = ThresholdParam, k: int = KParam):
        """Tags for every title of an uploaded file."""
        tag_model, version = get_model(model, version)
        titles = read_titles(file.filename, file.file.read())
        threshold = tag_model.threshold if threshold is None else threshold
        results = tag_model.predict(titles, k=k, threshold=threshold)
        monitor.record_scores(tag_model.name, version, results)
        return {"model": tag_model.name, "version": version, "threshold": threshold, "count": len(titles),
                "predictions": [{"title": t, **r} for t, r in zip(titles, results)]}

    @app.get("/v1/models", tags=["Modèles"])
    def list_models():
        """Every model and version available right now (the interface builds its menus from this)."""
        return {"default": app.state.registry.default, "models": app.state.registry.describe(),
                "file_types": FILE_TYPES, "max_compared": MAX_COMPARED, "definitions": DEFINITIONS}

    @app.post("/v1/models/refresh", tags=["Modèles"])
    def refresh_models(x_api_key: str = Header("", description="Needed if the service has an ADMIN_KEY")):
        """Look for new versions now: each one is tested, then served or rejected. No restart needed."""
        if admin_key and not hmac.compare_digest(x_api_key.encode(), admin_key.encode()):
            raise HTTPException(401, "X-API-Key is missing or wrong (new versions are also found every few minutes)")
        changes = app.state.registry.refresh()
        return {**changes, "sync": app.state.registry.status()}

    @app.get("/v1/models/{name}", tags=["Modèles"])
    def model_card(name: str):
        """Model card: description, production version, and every version with its metrics, cut-off and tests."""
        return {"name": name, **describe_model(name)}

    @app.get("/v1/models/{name}/cutoffs", tags=["Modèles"])
    def cutoffs(name: str, version: str | None = VersionParam):
        """Precision and recall of a version for each cut-off, measured on validation (no rows: not measured)."""
        describe_model(name)
        try:
            return {"model": name, "version": app.state.registry.resolve(name, version),
                    **app.state.registry.cutoffs(name, version)}
        except KeyError as e:
            raise HTTPException(400, e.args[0])

    @app.get("/v1/metrics", tags=["Modèles"])
    def metrics():
        """Metrics of every version (validation and test sets) and the feedback received by each one."""
        return {"success_criterion": {"metric": "test_precision@1", "minimum": SUCCESS_CRITERION},
                "selection_metric": SELECTION_METRIC,
                "versions": [{"model": name, "version": v, "production": v == info["production"],
                              "threshold": meta["threshold"], "metrics": meta["metrics"],
                              "feedback": app.state.feedback.summary(name, v)}
                             for name, info in app.state.registry.describe().items()
                             for v, meta in info["versions"].items()]}

    @app.get("/v1/tags", tags=["Modèles"])
    def list_tags(model: str | None = ModelParam, version: str | None = VersionParam):
        """The tags a model can suggest."""
        registry = app.state.registry
        name = model or registry.default
        if name is None:
            raise HTTPException(503, "No model available: run `python src/train.py` first")
        try:
            version = registry.resolve(name, version)
            tags = registry.versions[name][version]["tags"]
        except KeyError as e:
            raise HTTPException(400, e.args[0])
        return {"model": name, "version": version, "count": len(tags), "tags": tags}

    @app.get("/v1/examples", tags=["Modèles"])
    def examples():
        """Example titles to try."""
        return {"examples": EXAMPLES}

    @app.get("/v1/monitoring", tags=["Suivi"])
    def monitoring():
        """Since the last start: volume, errors, response times, memory, and drift of the scores."""
        return {**monitor.summary(), "drift": monitor.drift(app.state.registry.drift_reference)}

    @app.post("/v1/feedback", status_code=201, tags=["Suivi"])
    def feedback(entry: FeedbackIn):
        """Tell whether a prediction was right, to follow the quality in production."""
        known = set(list_tags(entry.model, entry.version)["tags"])
        unknown = sorted(set(entry.suggested_tags + entry.correct_tags) - known)
        if unknown:
            raise HTTPException(400, f"Unknown tags: {unknown}")
        app.state.feedback.add({"at": _now(), **entry.model_dump()})
        return {"status": "recorded"}

    static_openapi = app.openapi

    def openapi() -> dict:
        """The documentation (/docs) offers the models served right now: it is completed at each display."""
        schema = copy.deepcopy(static_openapi())
        registry = getattr(app.state, "registry", None)
        return document_models(schema, registry.describe()) if registry and registry.versions else schema

    app.openapi = openapi
    return app


app = create_app()
