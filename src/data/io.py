"""Read-only access to raw competition files + dtype preparation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.core import ROOT


def raw_path(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"]["raw_dir"] / cfg["paths"][key]


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suf in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", low_memory=False)
    if suf in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {path}")


def load_round(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, test, sample_submission). Raw files are never modified."""
    return (read_table(raw_path(cfg, "train")),
            read_table(raw_path(cfg, "test")),
            read_table(raw_path(cfg, "sample_submission")))


def feature_columns(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> list[str]:
    d = cfg["data"]
    excluded = {d["id_col"], d["train_target_col"], *(d.get("drop_cols") or [])}
    # only columns present in BOTH train and test can be features
    return [c for c in train.columns if c not in excluded and c in test.columns]


def categorical_columns(df: pd.DataFrame, cols: list[str], cfg: dict) -> list[str]:
    spec = cfg["data"].get("categorical_cols", "auto")
    if spec == "auto":
        return [c for c in cols if df[c].dtype == object or str(df[c].dtype) in ("category", "bool", "string", "str")]
    return [c for c in (spec or []) if c in cols]


def prepare_frames(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], cat_cols: list[str]):
    """Cast categoricals to a shared pandas Categorical dtype.
    Category vocabulary comes from TRAIN only (unseen test levels -> NaN).
    This uses no label information, so it is not target leakage."""
    Xtr, Xte = train[cols].copy(), test[cols].copy()
    for c in cat_cols:
        cats = pd.Index(pd.unique(train[c].dropna().astype(str)))
        dtype = pd.CategoricalDtype(categories=cats)
        Xtr[c] = train[c].astype(str).where(train[c].notna()).astype(dtype)
        Xte[c] = test[c].astype(str).where(test[c].notna()).astype(dtype)
    return Xtr, Xte
