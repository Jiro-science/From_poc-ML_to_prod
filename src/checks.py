"""Automated inference test of a model version.

The API runs it every time it loads a version: one that fails is rejected and never answers a request.
The accuracy test needs the dataset, so it is in quality.py and runs before publishing and in the CI.
"""
from __future__ import annotations

import numpy as np

PROBES = ["How to merge two dictionaries in Python?", "sql", "é ü 漢字 <b>&</b> ???", "word " * 60]


class CheckFailed(Exception):
    """A model version did not pass its technical tests."""


def require(condition, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def smoke_test(model) -> None:
    """The version answers, with well-formed scores. Raises CheckFailed otherwise."""
    require(model.tags and len(set(model.tags)) == len(model.tags), "tags are missing or duplicated")
    require(0 < model.threshold < 1, f"threshold {model.threshold} is not between 0 and 1")
    scores = np.asarray(model.scores(PROBES))
    require(scores.shape == (len(PROBES), len(model.tags)),
            f"scores have shape {scores.shape}, expected {(len(PROBES), len(model.tags))}")
    require(np.isfinite(scores).all(), "some scores are not finite")
    require(scores.min() >= 0 and scores.max() <= 1, "some scores are outside [0, 1]")
    require(np.ptp(scores, axis=0).max() > 1e-6, "the scores do not depend on the title")
