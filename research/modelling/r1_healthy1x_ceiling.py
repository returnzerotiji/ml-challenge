"""Gate 0 of the healthy-1X ceiling experiment (3 Dec). Strict out-of-fold on the saved folds:
for each outer fold, fit the healthy-level model on HEALTHY rows of the 4 training folds only, predict the
held-out fold; R^2 = 1 - var(residual) / var(target) over the held-out healthy rows of all 5 folds (the same
definition as the 0.755 baseline). Gate: wide model R^2 >= 0.80, else KILL.

Usage: python -m research.modelling.r1_healthy1x_ceiling
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features.registry import LevelGBM, LevelGBMWide, clean_for_1x
from src.utils.core import ROOT

GATE = 0.80


def main():
    F = pd.read_parquet(ROOT / "data/processed/r1_train_v5.parquet")
    X = F.drop(columns=["id", "label"])
    for c in ["machine_type", "sensor_mount", "bearing_model"]:
        X[c] = X[c].astype(str).astype("category")
    classes = sorted(F.label.unique())
    y = F.label.map({c: i for i, c in enumerate(classes)}).to_numpy()
    H = y == classes.index("healthy")
    folds = pd.read_parquet(ROOT / "artifacts/oof/folds_round1_stratified_kfold_k5_r1_s42_h0.0.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    t1 = X["h_ord_1x"].astype(float).to_numpy()
    print(f"wide model: {len(clean_for_1x(X.columns))} 1X-free columns available to the LightGBM stage")
    res = {}
    for name, cls in [("current level_gbm (25 refs, incl. hum50)", LevelGBM), ("wide (1X-free columns, no hum50)", LevelGBMWide)]:
        t = time.time()
        r = np.full(len(y), np.nan)
        for k in range(5):
            tr, va = fo != k, fo == k
            fam = cls([], [], "multiclass", 42, healthy_code=1, targets=["h_ord_1x"]).fit(X[tr], pd.Series(y[tr]))
            out = fam.transform(X[va])
            r[va] = out[[c for c in out.columns if c.endswith("h_ord_1x") and "z_" not in c[:5]][0]].to_numpy()
        r2 = 1 - np.var(r[H]) / np.var(t1[H])
        fold_r2 = [1 - np.var(r[H & (fo == k)]) / np.var(t1[H & (fo == k)]) for k in range(5)]
        m = H | (y == classes.index("imbalance"))
        auc = roc_auc_score(y[m] == classes.index("imbalance"), r[m])
        res[name] = r2
        print(f"{name:42s} healthy OOF R2 {r2:.4f} (folds {np.round(fold_r2, 4).tolist()}) | "
              f"residual sd {np.std(r[H]):.4f} | AUC imbalance vs healthy {auc:.5f} | {time.time() - t:.0f}s")
    wide = res["wide (1X-free columns, no hum50)"]
    print(f"GATE 0 (R2 >= {GATE}): {'PASS' if wide >= GATE else 'FAIL -> KILL'} (wide R2 {wide:.4f})")


if __name__ == "__main__":
    main()
