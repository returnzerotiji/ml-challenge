"""Metric registry.

Each metric declares:
  fn(y_true, y_pred) -> float
  greater_is_better
  input: 'proba' (P(positive) for binary / (n, k) matrix for multiclass),
         'label', or 'value' (regression)

The competition metric is selected via config `task.metric`. When the
official definition is published, its exact formula must be checked
against the implementation here and pinned with a test in
tests/test_metrics.py (see "OFFICIAL" test section).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn import metrics as skm


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[[np.ndarray, np.ndarray], float]
    greater_is_better: bool
    input: str  # proba | label | value

    def __call__(self, y_true, y_pred) -> float:
        return float(self.fn(np.asarray(y_true), np.asarray(y_pred)))

    def better(self, a: float, b: float) -> bool:
        """True if score a is strictly better than b."""
        return a > b if self.greater_is_better else a < b


def _rmse(y, p):
    return np.sqrt(np.mean((y - p) ** 2))


def _rmsle(y, p):
    if np.any(y < 0) or np.any(p < 0):
        raise ValueError("RMSLE undefined for negative values")
    return np.sqrt(np.mean((np.log1p(y) - np.log1p(p)) ** 2))


def _mape(y, p):
    return np.mean(np.abs((y - p) / y))


def _logloss_binary(y, p, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def _qwk(y, p):
    return skm.cohen_kappa_score(y, p, weights="quadratic")


METRICS: dict[str, Metric] = {
    # binary, probability-based
    "roc_auc": Metric("roc_auc", skm.roc_auc_score, True, "proba"),
    "pr_auc": Metric("pr_auc", skm.average_precision_score, True, "proba"),
    "logloss": Metric("logloss", _logloss_binary, False, "proba"),
    "brier": Metric("brier", skm.brier_score_loss, False, "proba"),
    # multiclass probability
    "multi_logloss": Metric("multi_logloss", lambda y, p: skm.log_loss(y, p), False, "proba"),
    # label-based classification
    "accuracy": Metric("accuracy", skm.accuracy_score, True, "label"),
    "balanced_accuracy": Metric("balanced_accuracy", skm.balanced_accuracy_score, True, "label"),
    "f1": Metric("f1", skm.f1_score, True, "label"),
    "f1_macro": Metric("f1_macro", lambda y, p: skm.f1_score(y, p, average="macro"), True, "label"),
    "f1_weighted": Metric("f1_weighted", lambda y, p: skm.f1_score(y, p, average="weighted"), True, "label"),
    "mcc": Metric("mcc", skm.matthews_corrcoef, True, "label"),
    "qwk": Metric("qwk", _qwk, True, "label"),
    # regression
    "rmse": Metric("rmse", _rmse, False, "value"),
    "mse": Metric("mse", skm.mean_squared_error, False, "value"),
    "mae": Metric("mae", skm.mean_absolute_error, False, "value"),
    "rmsle": Metric("rmsle", _rmsle, False, "value"),
    "mape": Metric("mape", _mape, False, "value"),
    "r2": Metric("r2", skm.r2_score, True, "value"),
}


def get_metric(name: str) -> Metric:
    if name not in METRICS:
        raise KeyError(f"Unknown metric '{name}'. Implement it in metrics.py first. "
                       f"Known: {sorted(METRICS)}")
    return METRICS[name]
