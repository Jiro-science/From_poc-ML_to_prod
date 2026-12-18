"""Automated accuracy test of a model version, on the real validation and test data.

Runs before publishing (scripts/upload_models.py) and in the CI. Not deployed: it needs the dataset.
"""
import json
import time

import numpy as np

from checks import require
from models import binarize
from tagging import evaluate

METRIC_TOLERANCE = 0.02  # int8 kernels differ slightly from one CPU to another


def align(Y: np.ndarray, tags: list[str], model_tags: list[str]) -> np.ndarray:
    """The truth with the model's columns: it may know other tags than the dataset, in another order."""
    column = {tag: i for i, tag in enumerate(tags)}
    return np.column_stack([Y[:, column[t]] if t in column else np.zeros(len(Y), dtype=int) for t in model_tags])


def quality_test(model, validation, test, tags: list[str]) -> dict:
    """Measured metrics; raises CheckFailed if they do not match the ones announced in meta.json."""
    measured = {}
    for name, (titles, Y) in (("val", validation), ("test", test)):
        titles = [str(t) for t in titles]
        start = time.perf_counter()
        scores = model.scores(titles)
        measured[f"{name}_ms_per_title"] = round(1000 * (time.perf_counter() - start) / len(titles), 2)
        measured[f"{name}_precision@1"] = round(float(evaluate(align(Y, tags, model.tags), scores, model.threshold)["precision@1"]), 4)
    for metric in ("val_precision@1", "test_precision@1"):
        announced = model.metrics.get(metric)
        require(announced is not None, f"{metric} is missing from meta.json")
        require(abs(announced - measured[metric]) <= METRIC_TOLERANCE,
                f"{metric}: {announced} announced, {measured[metric]} measured")
    return measured


def cutoff_table(Y: np.ndarray, scores: np.ndarray) -> list[dict]:
    """Precision, recall and micro-F1 of the suggested tags for every cut-off from 0.01 to 0.99."""
    rows = []
    for threshold in np.arange(1, 100) / 100:
        suggested = binarize(scores, threshold)
        right = int((suggested * Y).sum())
        precision, recall = right / suggested.sum(), right / max(Y.sum(), 1)
        rows.append({"threshold": float(threshold), "precision": round(float(precision), 4),
                     "recall": round(float(recall), 4),
                     "micro_f1": round(float(2 * right / (suggested.sum() + Y.sum())), 4)})
    return rows


def drift_reference(scores: np.ndarray) -> dict:
    """Distribution of the best score on validation, in at most 10 bands: production is compared with it."""
    best = scores.max(axis=1)
    edges = np.unique(np.round(np.quantile(best, np.arange(1, 10) / 10), 4))
    counts = np.bincount(np.searchsorted(edges, best, side="right"), minlength=len(edges) + 1)
    return {"measured_on": "validation", "edges": edges.tolist(), "expected": (counts / counts.sum()).round(4).tolist()}


MEASURES = ("cutoffs.json", "reference.json")


def write_measures(directory, model, validation, tags: list[str]) -> None:
    """Next to the weights: the effect of each cut-off (interface) and the reference for drift (monitoring)."""
    titles, Y = validation
    scores = model.scores([str(t) for t in titles])
    cutoffs = {"measured_on": "validation", "rows": cutoff_table(align(Y, tags, model.tags), scores)}
    for file, content in zip(MEASURES, (cutoffs, drift_reference(scores))):
        if not (directory / file).exists():
            (directory / file).write_text(json.dumps(content), encoding="utf-8")
