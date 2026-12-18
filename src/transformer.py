"""Approach 2, full version: the fine-tuned transformer with PyTorch (training, checkpoints, loading).

Needs torch + transformers, so it is only used for training and for the compression step (compress.py).
The deployed API serves the compressed ONNX version (`OnnxTagModel` in models.py) and never imports this module.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from models import TagModel
from tagging import SEED, evaluate, tune_threshold

TRANSFORMER_NAME = "sentence-transformers/all-mpnet-base-v2"


class TransformerTagModel(TagModel):
    name = "transformer"
    MAX_LENGTH = 48  # titles are at most 42 tokens

    def __init__(self, model, tokenizer, tags, threshold, device=None, **kwargs):
        super().__init__(tags, threshold, **kwargs)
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

        model = AutoModelForSequenceClassification.from_pretrained(directory)
        tokenizer = AutoTokenizer.from_pretrained(directory)
        if not (Path(directory) / "meta.json").exists():  # any Hugging Face classifier
            return cls(model, tokenizer, list(model.config.id2label.values()), 0.5, device=device)
        meta = cls._read_meta(directory)
        return cls(model, tokenizer, meta["tags"], meta["threshold"], device=device, **cls._meta_kwargs(meta))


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
    tm = TransformerTagModel(model, AutoTokenizer.from_pretrained(model_name), tags, threshold=0.5,
                             description=f"{model_name} fine-tuné ({epochs} epochs max), PyTorch")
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
