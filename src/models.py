"""The two tag models: training, saving (checkpoints) and loading.

Both expose the same interface (`TagModel`), so the API does not care which one it serves.
A saved model is a directory holding the weights plus `meta.json` (tags, decision threshold, metrics).
"""
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union

from tagging import SEED, binarize, evaluate, tune_threshold

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TRANSFORMER_NAME = "sentence-transformers/all-mpnet-base-v2"


class TagModel:
    """Scores titles against `tags`; a tag is suggested when its score reaches `threshold` (top-1 always kept)."""

    name: str

    def __init__(self, tags: list[str], threshold: float, metrics: dict | None = None):
        self.tags = list(tags)
        self.threshold = round(float(threshold), 4)
        self.metrics = metrics or {}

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
        meta = {"model": self.name, "tags": self.tags, "threshold": self.threshold, "metrics": self.metrics}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @staticmethod
    def _read_meta(directory: Path) -> dict:
        return json.loads((Path(directory) / "meta.json").read_text(encoding="utf-8"))


# --- Approach 1: TF-IDF + logistic regression -------------------------------------------------

def build_tfidf_pipeline(C: float = 4.0):
    features = make_union(
        # keeps c#, c++, .net, asp.net as single tokens
        TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)[\w#+.]*\w[#+]*", sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )
    return make_pipeline(features, OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000), n_jobs=-1))


class TfidfTagModel(TagModel):
    name = "tfidf"

    def __init__(self, pipeline, tags, threshold, metrics=None):
        super().__init__(tags, threshold, metrics)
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
        return cls(joblib.load(Path(directory) / "model.joblib"), meta["tags"], meta["threshold"], meta["metrics"])


def train_tfidf(X_train, Y_train, X_val, Y_val, tags, C: float = 4.0) -> TfidfTagModel:
    pipeline = build_tfidf_pipeline(C).fit(X_train, Y_train)
    threshold = tune_threshold(Y_val, pipeline.predict_proba(X_val))
    return TfidfTagModel(pipeline, tags, threshold)


# --- Approach 2: fine-tuned transformer -------------------------------------------------------

class TransformerTagModel(TagModel):
    name = "transformer"
    MAX_LENGTH = 48  # titles are at most 42 tokens

    def __init__(self, model, tokenizer, tags, threshold, metrics=None, device=None):
        super().__init__(tags, threshold, metrics)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer

    def encode(self, titles):
        return self.tokenizer(list(titles), padding=True, truncation=True, max_length=self.MAX_LENGTH,
                              return_tensors="pt").to(self.device)

    @torch.no_grad()
    def scores(self, titles, batch_size: int = 128):
        self.model.eval()
        titles = list(titles)
        out = [torch.sigmoid(self.model(**self.encode(titles[i : i + batch_size])).logits).float().cpu().numpy()
               for i in range(0, len(titles), batch_size)]
        return np.vstack(out)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
        self._write_meta(directory)

    @classmethod
    def load(cls, directory: Path, device=None) -> "TransformerTagModel":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        meta = cls._read_meta(directory)
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        tokenizer = AutoTokenizer.from_pretrained(directory)
        return cls(model, tokenizer, meta["tags"], meta["threshold"], meta["metrics"], device)


def train_transformer(X_train, Y_train, X_val, Y_val, tags, checkpoint_dir: Path,
                      model_name: str = TRANSFORMER_NAME, epochs: int = 8, batch_size: int = 32,
                      encoder_lr: float = 5e-5, head_lr: float = 1e-3, pos_weight: float = 5.0,
                      seed: int = SEED, log=print) -> TransformerTagModel:
    """Fine-tune `model_name`; after each epoch the best model so far (val precision@1) is saved to `checkpoint_dir`."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tags = len(tags)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=n_tags, problem_type="multi_label_classification",
        id2label=dict(enumerate(tags)), label2id={t: i for i, t in enumerate(tags)},
    )
    tm = TransformerTagModel(model, AutoTokenizer.from_pretrained(model_name), tags, threshold=0.5)
    device = tm.device

    # Start from the prior: output bias = log-odds of each tag's frequency (otherwise BCE collapses to "no tag").
    out_layer = [m for n, m in model.named_modules()
                 if n.startswith("classifier") and isinstance(m, torch.nn.Linear) and m.out_features == n_tags][-1]
    prior = Y_train.mean(axis=0).clip(1e-3)
    with torch.no_grad():
        out_layer.bias.copy_(torch.tensor(np.log(prior / (1 - prior)), dtype=torch.float))

    is_head = lambda name: name.startswith("classifier")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not is_head(n)], "lr": encoder_lr},
        {"params": [p for n, p in model.named_parameters() if is_head(n)], "lr": head_lr},
    ], weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.full((n_tags,), pos_weight, device=device))
    n_steps = epochs * math.ceil(len(X_train) / batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * n_steps), n_steps)

    X_train = np.asarray(X_train)
    best_p1, best_state, t0 = -1.0, None, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        order = rng.permutation(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = order[i : i + batch_size]
            batch = tm.encode(X_train[idx])
            labels = torch.tensor(Y_train[idx], dtype=torch.float, device=device)
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            losses.append(loss.item())
        val_scores = tm.scores(X_val)
        metrics = evaluate(Y_val, val_scores, tune_threshold(Y_val, val_scores))
        log(f"epoch {epoch} | loss {np.mean(losses):.4f} | val P@1 {metrics['precision@1']:.3f} "
            f"micro-F1 {metrics['micro_f1']:.3f} | {time.time() - t0:.0f}s")
        if metrics["precision@1"] > best_p1:
            best_p1, best_state = metrics["precision@1"], copy.deepcopy(model.state_dict())
            tm.threshold = tune_threshold(Y_val, val_scores)
            tm.metrics = {"best_epoch": epoch, "val_precision@1": round(float(best_p1), 4)}
            tm.save(checkpoint_dir)  # checkpoint of the best epoch so far
            log(f"   checkpoint saved -> {checkpoint_dir}")
    model.load_state_dict(best_state)
    return tm


def download_models(models_dir: Path = MODELS_DIR) -> None:
    """In deployment the weights are not in the image: fetch them from the Hugging Face Hub repo named
    by the MODEL_REPO environment variable (e.g. "user/stackoverflow-tagger"), unless already there."""
    repo = os.environ.get("MODEL_REPO")
    if not repo or any(Path(models_dir).glob("*/meta.json")):
        return
    from huggingface_hub import snapshot_download

    print(f"Downloading the models from the Hugging Face Hub: {repo} ...", flush=True)
    snapshot_download(repo_id=repo, local_dir=models_dir, token=os.environ.get("HF_TOKEN"))


def load_models(models_dir: Path = MODELS_DIR) -> dict[str, TagModel]:
    """Every model found in `models_dir` (tfidf/ and/or transformer/), keyed by name."""
    models_dir = Path(models_dir)
    download_models(models_dir)
    found = {}
    if (models_dir / "tfidf" / "meta.json").exists():
        found["tfidf"] = TfidfTagModel.load(models_dir / "tfidf")
    if (models_dir / "transformer" / "meta.json").exists():
        found["transformer"] = TransformerTagModel.load(models_dir / "transformer")
    return found
