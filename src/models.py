"""The tag models served by the API (TF-IDF, compressed transformer) and the registry of their versions.

Every model exposes the same interface (`TagModel`), so the API does not care which one it serves.
A saved version is a directory models/<name>/v<N>/ holding the weights plus `meta.json`
(description, creation date, tags, decision threshold, metrics).
Light dependencies only (no PyTorch): training the transformer lives in transformer.py.
"""
from __future__ import annotations

import datetime
import gc
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union

from tagging import binarize, tune_threshold

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"  # training artefacts, not served
SELECTION_METRIC = "val_precision@1"  # production = best version on the validation set, never on the test set


class TagModel:
    """Scores titles against `tags`; a tag is suggested when its score reaches `threshold` (top-1 always kept)."""

    name: str

    def __init__(self, tags: list[str], threshold: float, metrics: dict | None = None, description: str = "",
                 created: str | None = None):
        self.tags = list(tags)
        self.threshold = round(float(threshold), 4)
        self.metrics = metrics or {}
        self.description = description
        self.created = created or datetime.date.today().isoformat()

    def scores(self, titles: list[str]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, titles: list[str], k: int = 3) -> list[dict]:
        """For each title: the suggested tags and the k best-scored tags."""
        if not titles:
            return []
        scores = self.scores(titles)
        chosen = binarize(scores, self.threshold)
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
                "tags": self.tags, "threshold": self.threshold, "metrics": self.metrics}
        (Path(directory) / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _read_meta(directory: Path) -> dict:
        return read_meta(directory)

    @staticmethod
    def _meta_kwargs(meta: dict) -> dict:
        return {"metrics": meta.get("metrics"), "description": meta.get("description", ""),
                "created": meta.get("created")}


def read_meta(directory: Path) -> dict:
    return json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))


# --- Approach 1: TF-IDF + logistic regression -------------------------------------------------

def build_tfidf_pipeline(C: float = 4.0, char_ngrams: bool = True):
    # keeps c#, c++, .net, asp.net as single tokens
    words = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)[\w#+.]*\w[#+]*", sublinear_tf=True)
    features = make_union(words, TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True,
                                                 min_df=2)) if char_ngrams else words
    return make_pipeline(features, OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000), n_jobs=-1))


class TfidfTagModel(TagModel):
    name = "tfidf"

    def __init__(self, pipeline, tags, threshold, **kwargs):
        super().__init__(tags, threshold, **kwargs)
        self.pipeline = pipeline

    def scores(self, titles):
        return self.pipeline.predict_proba(list(titles))

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, directory / "model.joblib")
        self._write_meta(directory)

    @classmethod
    def load(cls, directory: Path) -> "TfidfTagModel":
        meta = cls._read_meta(directory)
        return cls(joblib.load(Path(directory) / "model.joblib"), meta["tags"], meta["threshold"],
                   **cls._meta_kwargs(meta))


def train_tfidf(X_train, Y_train, X_val, Y_val, tags, C: float = 4.0, char_ngrams: bool = True) -> TfidfTagModel:
    pipeline = build_tfidf_pipeline(C, char_ngrams).fit(X_train, Y_train)
    threshold = tune_threshold(Y_val, pipeline.predict_proba(X_val))
    features = "mots (1-2 grammes) + caractères (2-5 grammes)" if char_ngrams else "mots (1-2 grammes) seuls"
    return TfidfTagModel(pipeline, tags, threshold,
                         description=f"TF-IDF {features}, régression logistique (C={C:g}) par tag")


# --- Approach 2, deployed version: the transformer compressed to ONNX --------------------------

class OnnxTagModel(TagModel):
    """The fine-tuned transformer exported to ONNX, weights quantized to int8 (see compress.py).

    Runs with onnxruntime + tokenizers only: no PyTorch, ~330 MB of RAM instead of ~860 MB.
    """
    name = "transformer"

    def __init__(self, session, tokenizer, tags, threshold, **kwargs):
        super().__init__(tags, threshold, **kwargs)
        self.session = session
        self.tokenizer = tokenizer  # padding and truncation are stored in tokenizer.json

    def scores(self, titles, batch_size: int = 32):
        titles = list(titles)
        # Titles sorted by length: a batch is padded to its longest title, so similar lengths waste less compute.
        order = np.argsort([len(t) for t in titles], kind="stable")
        out = np.empty((len(titles), len(self.tags)), dtype=np.float32)
        for i in range(0, len(titles), batch_size):
            idx = order[i : i + batch_size]
            encodings = self.tokenizer.encode_batch([titles[j] for j in idx])
            feeds = {"input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                     "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64)}
            logits = self.session.run(["logits"], feeds)[0]
            out[idx] = 1 / (1 + np.exp(-logits))
        return out

    @staticmethod
    def open_files(directory: Path):
        """(onnxruntime session, tokenizer) from model.onnx (+ model.onnx.data) and tokenizer.json."""
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "0"))  # 0 = all cores
        session = ort.InferenceSession(str(Path(directory) / "model.onnx"), options,
                                       providers=["CPUExecutionProvider"])
        return session, Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))

    @classmethod
    def load(cls, directory: Path) -> "OnnxTagModel":
        meta = cls._read_meta(directory)
        return cls(*cls.open_files(directory), meta["tags"], meta["threshold"], **cls._meta_kwargs(meta))


def load_model(directory: Path) -> TagModel:
    """One saved version, whatever its format (recognised by its weights file)."""
    directory = Path(directory)
    if (directory / "model.joblib").exists():
        return TfidfTagModel.load(directory)
    if (directory / "model.onnx").exists():
        return OnnxTagModel.load(directory)
    if (directory / "model.safetensors").exists():  # full PyTorch version: needs torch, not deployed
        from transformer import TransformerTagModel

        return TransformerTagModel.load(directory, device="cpu")
    raise FileNotFoundError(f"No model weights in {directory}")


# --- Versions ---------------------------------------------------------------------------------

def version_number(version: str) -> int:
    match = re.fullmatch(r"v(\d+)", version)
    return int(match.group(1)) if match else -1


def next_version_dir(name: str, models_dir: Path = MODELS_DIR) -> Path:
    """models/<name>/v<N+1>: every training or compression creates a new version, nothing is overwritten."""
    existing = [version_number(p.name) for p in (Path(models_dir) / name).glob("v*")]
    return Path(models_dir) / name / f"v{max(existing, default=0) + 1}"


class ModelRegistry:
    """Every version of every model found in models/<name>/v<N>/.

    The production version of a model is its best version on the validation set (precision@1; ties: the newest),
    so a new version only goes to production if it does better. Production versions are loaded at startup;
    another version is loaded on demand, and at most `max_extra` of them stay in memory (512 MB of RAM online).
    """

    def __init__(self, models_dir: Path = MODELS_DIR, max_extra: int | None = None):
        self.dir = Path(models_dir)
        self.max_extra = int(os.environ.get("MAX_EXTRA_VERSIONS", "1")) if max_extra is None else max_extra
        self.versions: dict[str, dict[str, dict]] = {}  # name -> version -> meta
        for model_dir in sorted(self.dir.iterdir()) if self.dir.is_dir() else []:
            found = {v.name: read_meta(v) for v in model_dir.glob("v*")
                     if version_number(v.name) > 0 and (v / "meta.json").exists()}
            if found:
                self.versions[model_dir.name] = dict(sorted(found.items(), key=lambda kv: version_number(kv[0])))
        self.production = {name: max(found, key=lambda v: (found[v].get("metrics", {}).get(SELECTION_METRIC, 0),
                                                           version_number(v)))
                           for name, found in self.versions.items()}
        self._loaded: dict[tuple[str, str], TagModel] = {}
        self._extra: OrderedDict[tuple[str, str], None] = OrderedDict()  # loaded non-production versions, LRU
        self._lock = threading.Lock()

    def load_production(self) -> None:
        for name, version in self.production.items():
            self.get(name, version)

    def resolve(self, name: str, version: str | None = None) -> str:
        """The version to use (production by default); KeyError if the model or the version does not exist."""
        if name not in self.versions:
            raise KeyError(f"Model '{name}' does not exist (available: {sorted(self.versions)})")
        version = version or self.production[name]
        if version not in self.versions[name]:
            raise KeyError(f"Version '{version}' of '{name}' does not exist (available: {list(self.versions[name])})")
        return version

    def get(self, name: str, version: str | None = None) -> TagModel:
        key = (name, self.resolve(name, version))
        with self._lock:
            if key in self._loaded:
                if key in self._extra:
                    self._extra.move_to_end(key)
                return self._loaded[key]
            is_extra = key[1] != self.production[name]
            if is_extra:  # free memory before loading another non-production version
                while self._extra and len(self._extra) >= self.max_extra:
                    del self._loaded[self._extra.popitem(last=False)[0]]
                gc.collect()
            model = load_model(self.dir / name / key[1])
            self._loaded[key] = model
            if is_extra:
                self._extra[key] = None
            return model

    def describe(self) -> dict:
        """What /health shows: every version of every model, which one is in production, which are loaded."""
        return {name: {"production": self.production[name],
                       "versions": {v: {"description": meta.get("description", ""), "created": meta.get("created"),
                                        "threshold": meta["threshold"], "metrics": meta.get("metrics", {}),
                                        "loaded": (name, v) in self._loaded}
                                    for v, meta in found.items()}}
                for name, found in self.versions.items()}


def download_models(models_dir: Path = MODELS_DIR) -> None:
    """Fetch every served version (tfidf/v*, transformer/v*) from the Hugging Face Hub repo named by the
    MODEL_REPO environment variable (e.g. "user/stackoverflow-tagger"), unless models_dir already has versions."""
    repo = os.environ.get("MODEL_REPO")
    if not repo or any(Path(models_dir).glob("*/v*/meta.json")):
        return
    from huggingface_hub import snapshot_download

    print(f"Downloading the models from the Hugging Face Hub: {repo} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=models_dir, token=os.environ.get("HF_TOKEN"),
                      allow_patterns=["tfidf/v*/*", "transformer/v*/*"])
