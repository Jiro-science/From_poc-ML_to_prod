"""The tag models served by the API (TF-IDF, compressed transformer) and the registry of their versions.

Every model exposes the same interface (`TagModel`), so the API does not care which one it serves.
A saved version is a directory models/<name>/v<N>/ holding the weights plus `meta.json`
(description, creation date, tags, decision threshold, metrics).
Deployed with the API, so inference only: training lives in tfidf.py, transformer.py and compress.py.
"""
from __future__ import annotations

import datetime
import gc
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np

from checks import PROBES, CheckFailed, smoke_test

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"  # training artefacts, not served
SELECTION_METRIC = "val_precision@1"  # production = best version on the validation set, never on the test set
SUCCESS_CRITERION = 0.70  # precision@1 on the test set, fixed before the POC
# Display names; a new model can bring its own with "label" and "summary" in its meta.json.
DISPLAY = {"transformer": ("Transformer (MPNet fine-tuné)",
                           "MPNet pré-entraîné, ré-entraîné sur nos titres, compressé pour la production."),
           "tfidf": ("TF-IDF + régression logistique", "Mots-clés pondérés + une régression par tag.")}


def binarize(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Tags whose score exceeds the threshold, always keeping at least the top-1 tag (a post has >= 1 tag)."""
    pred = (scores >= threshold).astype(int)
    pred[np.arange(len(scores)), scores.argmax(axis=1)] = 1
    return pred


class TagModel:
    """Scores titles against `tags`; a tag is suggested when its score reaches `threshold` (top-1 always kept)."""

    name: str

    def __init__(self, tags: list[str], threshold: float, metrics: dict | None = None, description: str = "",
                 created: str | None = None, extra: dict | None = None):
        self.tags = list(tags)
        self.threshold = round(float(threshold), 4)
        self.metrics = metrics or {}
        self.description = description
        self.created = created or datetime.date.today().isoformat()
        self.extra = extra or {}  # other meta.json fields: label, summary, activation...

    def scores(self, titles: list[str]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, titles: list[str], k: int = 3, threshold: float | None = None) -> list[dict]:
        """For each title: the suggested tags and the k best-scored tags. `threshold` overrides the cut-off."""
        if not titles:
            return []
        scores = self.scores(titles)
        chosen = binarize(scores, self.threshold if threshold is None else threshold)
        results = []
        for row, picked in zip(scores, chosen):
            order = row.argsort()[::-1]
            results.append({
                "tags": [self.tags[i] for i in order if picked[i]],
                "top_k": [{"tag": self.tags[i], "score": round(float(row[i]), 4)} for i in order[:k]],
            })
        return results

    def _write_meta(self, directory: Path) -> None:
        meta = {"model": self.name, "description": self.description, "created": self.created,
                "tags": self.tags, "threshold": self.threshold, "metrics": self.metrics, **self.extra}
        (Path(directory) / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _read_meta(directory: Path) -> dict:
        return read_meta(directory)

    @staticmethod
    def _meta_kwargs(meta: dict) -> dict:
        return {"metrics": meta.get("metrics"), "description": meta.get("description", ""),
                "created": meta.get("created"),
                "extra": {k: v for k, v in meta.items() if k not in ("model", "description", "created", "tags",
                                                                     "threshold", "metrics")}}


def read_meta(directory: Path) -> dict:
    return json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))


def check_meta(meta: dict) -> None:
    """What the registry needs to rank and describe a version. Raises if the file would break the other models."""
    float(meta["threshold"]), list(meta["tags"])
    for name, value in (meta.get("metrics") or {}).items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"metric {name} is not a number: {value!r}")


def activate(values: np.ndarray, activation: str) -> np.ndarray:
    """Raw model outputs to scores in [0, 1]."""
    if activation == "sigmoid":
        return 1 / (1 + np.exp(-values))
    if activation == "softmax":
        exp = np.exp(values - values.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)
    if activation == "none":  # already probabilities
        return values
    raise ValueError(f"Unknown activation '{activation}' (sigmoid, softmax or none)")


# --- Format 1: a pickled Python model (scikit-learn or the same interface) ----------------------

class TfidfTagModel(TagModel):
    """Any pickled pipeline that takes titles: TF-IDF + logistic regression here, or another classifier."""
    name = "tfidf"
    FILES = ("*.joblib", "*.pkl", "*.pickle")

    def __init__(self, pipeline, tags, threshold, **kwargs):
        super().__init__(tags, threshold, **kwargs)
        self.pipeline = pipeline

    def scores(self, titles):
        if hasattr(self.pipeline, "predict_proba"):
            scores = self.pipeline.predict_proba(list(titles))
            if isinstance(scores, list):  # random forests, k-NN...: one (n, 2) array per tag
                scores = np.column_stack([s[:, 1] if s.shape[1] > 1 else np.zeros(len(s)) for s in scores])
        elif hasattr(self.pipeline, "decision_function"):  # SVM...: a margin, not a probability
            scores = activate(self.pipeline.decision_function(list(titles)), "sigmoid")
        else:
            raise TypeError("The model has neither predict_proba nor decision_function")
        return np.asarray(scores)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, directory / "model.joblib")
        self._write_meta(directory)

    @classmethod
    def load(cls, directory: Path) -> "TfidfTagModel":
        meta = cls._read_meta(directory)
        return cls(joblib.load(find_file(directory, *cls.FILES)), meta["tags"], meta["threshold"],
                   **cls._meta_kwargs(meta))


# --- Format 2: ONNX, the common export format of PyTorch, TensorFlow/Keras, XGBoost, scikit-learn... -------

class OnnxTagModel(TagModel):
    """An ONNX model run by onnxruntime, without the library that trained it (our transformer: see compress.py).

    With a tokenizer.json, the model receives token ids (BERT, MPNet, DistilBERT...); without, the titles themselves.
    `activation` in meta.json turns its outputs into scores (default: sigmoid with a tokenizer, none without).
    """
    name = "transformer"

    def __init__(self, session, tokenizer, tags, threshold, **kwargs):
        super().__init__(tags, threshold, **kwargs)
        self.session = session
        self.tokenizer = tokenizer  # padding and truncation are stored in tokenizer.json

    def _run(self, titles: list[str]) -> np.ndarray:
        inputs = self.session.get_inputs()
        if self.tokenizer is None:
            shape = (len(titles), 1) if len(inputs[0].shape or []) == 2 else (len(titles),)
            feeds = {inputs[0].name: np.array(titles, dtype=object).reshape(shape)}
        else:
            encodings = self.tokenizer.encode_batch(titles)
            known = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
            feeds = {i.name: np.array([getattr(e, known[i.name]) for e in encodings], dtype=np.int64) for i in inputs}
        for output in self.session.run(None, feeds):  # some models also return the predicted classes
            if isinstance(output, np.ndarray) and output.shape == (len(titles), len(self.tags)) \
                    and np.issubdtype(output.dtype, np.floating):
                return output
        raise ValueError(f"The ONNX model has no float output of shape (titles, {len(self.tags)} tags)")

    def scores(self, titles, batch_size: int = 32):
        titles = list(titles)
        activation = self.extra.get("activation", "none" if self.tokenizer is None else "sigmoid")
        # Titles sorted by length: a batch is padded to its longest title, so similar lengths waste less compute.
        order = np.argsort([len(t) for t in titles], kind="stable")
        out = np.empty((len(titles), len(self.tags)), dtype=np.float32)
        for i in range(0, len(titles), batch_size):
            idx = order[i : i + batch_size]
            out[idx] = activate(self._run([titles[j] for j in idx]), activation)
        return out

    @staticmethod
    def open_files(directory: Path):
        """(onnxruntime session, tokenizer or None) from the .onnx file (+ its .data) and tokenizer.json."""
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "0"))  # 0 = all cores
        session = ort.InferenceSession(str(find_file(directory, "*.onnx")), options,
                                       providers=["CPUExecutionProvider"])
        tokenizer = Path(directory) / "tokenizer.json"
        return session, Tokenizer.from_file(str(tokenizer)) if tokenizer.exists() else None

    @classmethod
    def load(cls, directory: Path) -> "OnnxTagModel":
        meta = cls._read_meta(directory)
        return cls(*cls.open_files(directory), meta["tags"], meta["threshold"], **cls._meta_kwargs(meta))


# --- Format 3: anything else, with an adapter shipped with the model ----------------------------

class CustomTagModel(TagModel):
    """The version brings its own model.py, next to files of any format:

        def load(directory):              # pathlib.Path of the version
            ...
            return scores                 # function: list of n titles -> array (n, number of tags) in [0, 1]

    Like a pickle, it is code run by the API: only publish versions you trust.
    """

    def __init__(self, function, tags, threshold, **kwargs):
        super().__init__(tags, threshold, **kwargs)
        self.function = function

    def scores(self, titles):
        return np.asarray(self.function(list(titles)), dtype=float)

    @classmethod
    def load(cls, directory: Path) -> "CustomTagModel":
        directory = Path(directory)
        meta = cls._read_meta(directory)
        name = f"custom_model_{directory.parent.name}_{directory.name}"
        spec = importlib.util.spec_from_file_location(name, directory / "model.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return cls(module.load(directory), meta["tags"], meta["threshold"], **cls._meta_kwargs(meta))


def find_file(directory: Path, *patterns: str) -> Path | None:
    return next((f for pattern in patterns for f in sorted(Path(directory).glob(pattern))), None)


def load_model(directory: Path) -> TagModel:
    """One saved version, whatever its format (recognised by its files)."""
    directory = Path(directory)
    if (directory / "model.py").exists():
        return CustomTagModel.load(directory)
    if find_file(directory, "*.onnx"):
        return OnnxTagModel.load(directory)
    if find_file(directory, *TfidfTagModel.FILES):
        return TfidfTagModel.load(directory)
    files = sorted(f.name for f in directory.iterdir() if f.name != "meta.json")
    raise ValueError(f"Format not served directly: {files}. Convert it with scripts/import_model.py, "
                     "or add a model.py adapter")


# --- Versions ---------------------------------------------------------------------------------

def version_number(version: str) -> int:
    match = re.fullmatch(r"v(\d+)", version)
    return int(match.group(1)) if match else -1


def next_version_dir(name: str, models_dir: Path = MODELS_DIR) -> Path:
    """models/<name>/v<N+1>: every training or compression creates a new version, nothing is overwritten."""
    existing = [version_number(p.name) for p in (Path(models_dir) / name).glob("v*")]
    return Path(models_dir) / name / f"v{max(existing, default=0) + 1}"


# The running API reads the (public) Hub repository with the standard library: importing huggingface_hub
# would keep memory that the 512 MB of the free hosting cannot spare.

def hub_files(repo: str) -> list[str]:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=30) as response:
        return [f["rfilename"] for f in json.load(response)["siblings"]]


def hub_download(repo: str, file: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(file)}"
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as out:
        shutil.copyfileobj(response, out, 2**20)
        expected = response.headers.get("Content-Length")
    if expected is not None and target.stat().st_size != int(expected):
        raise OSError(f"{file}: incomplete download")


class ModelRegistry:
    """Every version of every model found in models/<name>/v<N>/, kept up to date while the API runs.

    `refresh()` looks for new versions (on the Hugging Face Hub if `repo` is set, then on disk), so a model
    released on the Hub is served without rebuilding or restarting the API. Every version passes `smoke_test`
    when it is loaded; one that fails is rejected and never used.

    The production version of a model is its best version on the validation set (precision@1; ties: the newest),
    so a new version only goes to production if it does better. At most `max_extra` non-production versions stay
    in memory, and the weights in memory stay under `max_mb` (0: no limit; 512 MB of RAM online).
    """

    def __init__(self, models_dir: Path = MODELS_DIR, max_extra: int | None = None, repo: str | None = None,
                 max_mb: float | None = None):
        self.dir = Path(models_dir)
        self.repo = repo
        self.max_extra = int(os.environ.get("MAX_EXTRA_VERSIONS", "1")) if max_extra is None else max_extra
        self.max_mb = float(os.environ.get("MAX_LOADED_MB", "0")) if max_mb is None else max_mb
        self.versions: dict[str, dict[str, dict]] = {}  # name -> version -> meta
        self.production: dict[str, str] = {}
        self.rejected: dict[tuple[str, str], str] = {}  # (name, version) -> reason
        self.last_refresh: str | None = None
        self.sync_error: str | None = None
        self._tested: dict[tuple[str, str], float] = {}  # versions that passed -> ms per title
        self._loaded: OrderedDict[tuple[str, str], TagModel] = OrderedDict()  # least recently used first
        self._lock = threading.RLock()  # protects the state and the loading of models
        self._refresh_lock = threading.Lock()  # one refresh at a time
        self._publish(self._scan())

    # --- which versions exist

    def _scan(self, allowed: set[tuple[str, str]] | None = None) -> dict[str, dict[str, dict]]:
        """Versions on disk; `allowed` keeps only those still published on the Hub (removing one = rollback)."""
        versions = {}
        for model_dir in sorted(self.dir.iterdir()) if self.dir.is_dir() else []:
            found = {}
            for path in model_dir.glob("v*"):
                key = (model_dir.name, path.name)
                if version_number(path.name) < 1 or not (path / "meta.json").exists() \
                        or (allowed is not None and key not in allowed):
                    continue
                try:
                    meta = read_meta(path)
                    check_meta(meta)
                    found[path.name] = meta
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    self.rejected[key] = f"invalid meta.json: {e!r}"
            if found:
                versions[model_dir.name] = dict(sorted(found.items(), key=lambda kv: version_number(kv[0])))
        return versions

    def _publish(self, versions: dict[str, dict[str, dict]]) -> None:
        """Make these versions (minus the rejected ones) available and choose the production of each model."""
        with self._lock:
            kept = {name: {v: meta for v, meta in found.items() if (name, v) not in self.rejected}
                    for name, found in versions.items()}
            self.versions = {name: found for name, found in kept.items() if found}
            self.production = {name: max(found, key=lambda v: (self._selection_score(name, v), version_number(v)))
                               for name, found in self.versions.items()}
            for key in list(self._loaded):
                if key[1] not in self.versions.get(key[0], {}):
                    del self._loaded[key]

    def _selection_score(self, name: str, version: str) -> float:
        return (self.versions[name][version].get("metrics") or {}).get(SELECTION_METRIC, 0)

    def _download_new(self) -> tuple[set[tuple[str, str]], list[str]]:
        """Download the versions of the Hub that are not on disk. Returns every version published there, and the
        failed downloads: they do not hold back the other versions, and are tried again at the next refresh."""
        files = hub_files(self.repo)
        published = {(m[1], m[2]) for f in files
                     if (m := re.fullmatch(r"([A-Za-z0-9][\w-]*)/(v\d+)/meta\.json", f))}
        staging, failed = self.dir / ".staging", []
        for name, version in sorted(published):
            target = self.dir / name / version
            if target.exists():
                continue
            # downloaded aside, then moved: a half-downloaded version is never visible
            shutil.rmtree(staging, ignore_errors=True)
            try:
                for file in files:
                    if re.fullmatch(rf"{name}/{version}/([\w-][\w.-]*/)*[\w-][\w.-]*", file):
                        hub_download(self.repo, file, staging / file)
                target.parent.mkdir(parents=True, exist_ok=True)
                (staging / name / version).rename(target)
            except OSError as e:  # network, disk
                failed.append(f"{name}/{version} not downloaded ({type(e).__name__}: {e})")
        shutil.rmtree(staging, ignore_errors=True)
        return published, failed

    def refresh(self) -> dict:
        """Discover, test and publish new versions. Returns {"added", "removed", "rejected"} as "name/vN"."""
        with self._refresh_lock:
            before = {(n, v) for n, found in self.versions.items() for v in found}
            already_rejected = set(self.rejected)
            allowed = None
            if self.repo:
                try:
                    allowed, failed = self._download_new()
                    self.sync_error = "; ".join(failed)[:300] or None
                except Exception as e:  # Hub unreachable: keep serving the versions we have
                    self.sync_error = f"{type(e).__name__}: {e}"[:300]
                    self.load_production()
                    self.last_refresh = _now()
                    return {"added": [], "removed": [], "rejected": []}
            versions = self._scan(allowed)
            # test the new versions before anyone can use them
            for name, found in versions.items():
                for version in found:
                    key = (name, version)
                    if key not in before and key not in self.rejected:
                        try:
                            with self._lock:
                                self._load(key)
                        except CheckFailed:
                            pass  # recorded in self.rejected
            self._publish(versions)
            self.load_production()
            self.last_refresh = _now()
            after = {(n, v) for n, found in self.versions.items() for v in found}
            label = lambda keys: sorted(f"{n}/{v}" for n, v in keys)
            return {"added": label(after - before), "removed": label(before - after),
                    "rejected": label(set(self.rejected) - already_rejected)}

    # --- models in memory

    def load_production(self) -> None:
        """Test the production versions not tested yet, the best model last; as many as fit stay in memory.
        If one fails, the next best version takes its place. The others are loaded again when a request needs them."""
        for name in reversed(self.ranking()):
            while name in self.production and (name, self.production[name]) not in self._tested:
                try:
                    self.get(name)
                except CheckFailed:
                    continue  # get() rejected it and chose another production version
        self.load_default()

    def load_default(self) -> None:
        """Load the default model only: enough to start answering, however many models there are."""
        while (name := self.default) is not None:
            try:
                self.get(name)
                return
            except CheckFailed:
                continue

    def ranking(self) -> list[str]:
        """Model names, the best production version on the validation set first."""
        with self._lock:
            return sorted(self.production, key=lambda n: -self._selection_score(n, self.production[n]))

    @property
    def default(self) -> str | None:
        """The model that answers when none is asked: the best one."""
        return next(iter(self.ranking()), None)

    def resolve(self, name: str, version: str | None = None) -> str:
        """The version to use (production by default); KeyError if the model or the version does not exist."""
        with self._lock:
            if name not in self.versions:
                raise KeyError(f"Model '{name}' does not exist (available: {sorted(self.versions)})")
            version = version or self.production[name]
            if version not in self.versions[name]:
                raise KeyError(f"Version '{version}' of '{name}' does not exist "
                               f"(available: {list(self.versions[name])})")
            return version

    def get(self, name: str, version: str | None = None) -> TagModel:
        """The loaded model; CheckFailed if it does not pass its technical tests (it is then rejected)."""
        with self._lock:
            key = (name, self.resolve(name, version))
            try:
                return self._load(key)
            except CheckFailed:
                self._publish(self.versions)
                raise

    def _load(self, key: tuple[str, str]) -> TagModel:
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]
        try:
            if self.max_mb and self._size_mb(key) > self.max_mb:
                raise MemoryError(f"{self._size_mb(key):.0f} MB of weights, at most {self.max_mb:.0f} MB can be served")
            self._make_room(key)
            model = load_model(self.dir / key[0] / key[1])
            model.name = key[0]
            smoke_test(model)
        except Exception as e:
            self.rejected[key] = f"{type(e).__name__}: {e}"[:300]
            raise CheckFailed(f"{key[0]} {key[1]} failed its technical tests: {self.rejected[key]}") from e
        start = time.perf_counter()
        model.scores(PROBES[:1] * 8)  # a small batch, as in a file of titles
        self._tested[key] = round(1000 * (time.perf_counter() - start) / 8, 1)
        self._loaded[key] = model
        return model

    def _size_mb(self, key: tuple[str, str]) -> float:
        return sum(f.stat().st_size for f in (self.dir / key[0] / key[1]).rglob("*")
                   if f.is_file()) / 2**20

    def _make_room(self, key: tuple[str, str]) -> None:
        """Unload versions before loading `key`: older ones first, then (last resort) production versions, the same
        model's first and the default model last. They are loaded again at their next request."""
        is_extra = lambda k: self.production.get(k[0]) != k[1]
        extras = [k for k in self._loaded if is_extra(k)]
        while is_extra(key) and extras and len(extras) >= self.max_extra:
            del self._loaded[extras.pop(0)]
        if self.max_mb:
            production, default = [k for k in self._loaded if not is_extra(k)], self.default
            victims = extras + sorted(production, key=lambda k: (k[0] == default, k[0] != key[0]))
            while victims and sum(map(self._size_mb, self._loaded)) + self._size_mb(key) > self.max_mb:
                del self._loaded[victims.pop(0)]
        gc.collect()

    # --- descriptions

    def _measure(self, name: str, version: str | None, file: str) -> dict | None:
        path = self.dir / name / self.resolve(name, version) / file
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def cutoffs(self, name: str, version: str | None = None) -> dict:
        return self._measure(name, version, "cutoffs.json") or {"measured_on": None, "rows": []}

    def drift_reference(self, name: str, version: str | None = None) -> dict | None:
        return self._measure(name, version, "reference.json")

    def describe(self) -> dict:
        """Every model, best first: display name, production version, and all versions with metrics, cut-off and tests."""
        with self._lock:
            result = {}
            for name in self.ranking():
                found = self.versions[name]
                label, summary = DISPLAY.get(name, (name, ""))
                prod = found[self.production[name]]
                result[name] = {
                    "label": prod.get("label", label), "summary": prod.get("summary", summary),
                    "production": self.production[name],
                    "versions": {v: {"description": meta.get("description", ""), "created": meta.get("created"),
                                     "threshold": meta["threshold"], "metrics": meta.get("metrics") or {},
                                     "n_tags": len(meta["tags"]), "loaded": (name, v) in self._loaded,
                                     "tests": "passed" if (name, v) in self._tested else "pending",
                                     "ms_per_title": self._tested.get((name, v))}
                                 for v, meta in found.items()}}
            return result

    def status(self) -> dict:
        with self._lock:
            return {"source": self.repo or "local disk", "last_refresh": self.last_refresh, "error": self.sync_error,
                    "rejected": {f"{n}/{v}": reason for (n, v), reason in self.rejected.items()}}


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def download_models(models_dir: Path = MODELS_DIR) -> None:
    """Build time: fetch every served version (<model>/v<N>) from the Hub repo named by the MODEL_REPO environment
    variable (e.g. "user/stackoverflow-tagger"), unless models_dir already has versions."""
    repo = os.environ.get("MODEL_REPO")
    if not repo or any(Path(models_dir).glob("*/v*/meta.json")):
        return
    from huggingface_hub import snapshot_download

    print(f"Downloading the models from the Hugging Face Hub: {repo} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=models_dir, token=os.environ.get("HF_TOKEN"),
                      allow_patterns=["*/v*/*"])
