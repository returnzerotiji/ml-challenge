"""Reproducible fold generation.

Folds are materialised once per (scheme, seed, n_splits) and saved, so every
experiment on that scheme is evaluated on IDENTICAL splits -> differences
between experiments are not confounded by split noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)


def _strat_labels(y: pd.Series, task_type: str, n_bins: int = 10) -> np.ndarray:
    if task_type == "regression":
        # stratify regression on target quantile bins
        return pd.qcut(y.rank(method="first"), q=n_bins, labels=False).to_numpy()
    return y.to_numpy()


def make_folds(
    df: pd.DataFrame,
    target_col: str,
    task_type: str,
    scheme: str,
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 42,
    group_col: str | None = None,
    time_col: str | None = None,
) -> pd.DataFrame:
    """Return a DataFrame [row_idx, repeat, fold] where `fold` is the
    validation fold that row belongs to (-1 if never validated, e.g. the
    earliest block in time-series CV)."""
    n = len(df)
    out = []
    for r in range(n_repeats):
        rs = seed + r
        fold = np.full(n, -1, dtype=int)
        X = np.zeros(n)
        if scheme == "kfold":
            it = KFold(n_splits, shuffle=True, random_state=rs).split(X)
        elif scheme == "stratified_kfold":
            it = StratifiedKFold(n_splits, shuffle=True, random_state=rs).split(
                X, _strat_labels(df[target_col], task_type))
        elif scheme == "group_kfold":
            _need(group_col, scheme)
            # GroupKFold supports shuffle only in newer sklearn; permute groups manually
            g = df[group_col].to_numpy()
            uniq = pd.unique(g)
            perm = {u: i for i, u in enumerate(np.random.default_rng(rs).permutation(uniq))}
            it = GroupKFold(n_splits).split(X, groups=np.vectorize(perm.get)(g))
        elif scheme == "stratified_group_kfold":
            _need(group_col, scheme)
            it = StratifiedGroupKFold(n_splits, shuffle=True, random_state=rs).split(
                X, _strat_labels(df[target_col], task_type), df[group_col])
        elif scheme == "time_series":
            _need(time_col, scheme)
            if n_repeats > 1:
                raise ValueError("time_series CV is deterministic; use n_repeats=1")
            order = np.argsort(df[time_col].to_numpy(), kind="stable")
            it = ((order[tr], order[va]) for tr, va in TimeSeriesSplit(n_splits).split(order))
        else:
            raise ValueError(f"Unknown scheme {scheme}")
        for k, (_, va) in enumerate(it):
            fold[va] = k
        out.append(pd.DataFrame({"row_idx": np.arange(n), "repeat": r, "fold": fold}))
    return pd.concat(out, ignore_index=True)


def train_idx_for(folds: pd.DataFrame, repeat: int, k: int, scheme: str) -> tuple[np.ndarray, np.ndarray]:
    f = folds[folds.repeat == repeat]
    va = f.row_idx[f.fold == k].to_numpy()
    if scheme == "time_series":
        # train only on strictly earlier folds (expanding window)
        tr = f.row_idx[(f.fold < k) | ((f.fold == -1))].to_numpy()
    else:
        tr = f.row_idx[(f.fold != k) & (f.fold != -1)].to_numpy()
    return tr, va


def carve_holdout(df: pd.DataFrame, frac: float, seed: int, target_col: str, task_type: str,
                  group_col: str | None = None, time_col: str | None = None) -> np.ndarray:
    """Boolean mask of holdout rows (never used for selection until final check)."""
    n = len(df)
    mask = np.zeros(n, dtype=bool)
    if frac <= 0:
        return mask
    if time_col:
        cut = np.quantile(df[time_col].rank(method="first"), 1 - frac)
        return (df[time_col].rank(method="first") > cut).to_numpy()
    rng = np.random.default_rng(seed + 10_000)
    if group_col:
        g = pd.unique(df[group_col])
        hold = set(rng.choice(g, size=max(1, int(len(g) * frac)), replace=False))
        return df[group_col].isin(hold).to_numpy()
    if task_type != "regression":
        for _, idx in df.groupby(target_col).indices.items():
            mask[rng.choice(idx, size=int(round(len(idx) * frac)), replace=False)] = True
        return mask
    mask[rng.choice(n, size=int(n * frac), replace=False)] = True
    return mask


def save_folds(folds: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    folds.to_parquet(path, index=False)


def _need(col, scheme):
    if not col:
        raise ValueError(f"Scheme '{scheme}' requires its column to be set in config")
