"""Round 2: sea-normalised e001 (within-sea quantile mapping of every numeric feature).

LightGBM splits on feature ranks, so a monotone within-sea transform leaves the Arabian Sea model and its OOF
predictions unchanged. What changes is the Bay of Bengal side. Every numeric test feature is mapped through the Bay of
Bengal empirical distribution (25,000 unlabelled + 15,000 test ships pooled, no labels) onto the Arabian Sea
distribution: x -> Q_AS(F_BB(x)), using mid-ranks for ties and keeping NaN. Categorical columns are unchanged. e001's
fold models are re-trained bit-exactly (OOF checked against r2_e001_lgbm_base) and score the mapped test frame.

  python -m research.modelling.r2_seanorm <exp_id>
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import copy
import sys
import time

import numpy as np
import pandas as pd

from research.modelling.r2_s2_pseudo import E001, frames
from src import run_cv
from src.ensemble.nested_blend_cw import fast_f1, load
from src.models.zoo import fit_predict
from src.utils.core import ROOT, append_jsonl, read_jsonl, run_metadata


def quantile_map(a: np.ndarray, b_ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Map x (from the distribution of b_ref) onto the distribution of a: Q_a(F_b(x)), mid-rank CDF, NaN kept."""
    a = np.sort(a[np.isfinite(a)])
    b = np.sort(b_ref[np.isfinite(b_ref)])
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if len(a) == 0 or len(b) == 0:
        out[ok] = x[ok]
        return out
    lo = np.searchsorted(b, x[ok], side="left")
    hi = np.searchsorted(b, x[ok], side="right")
    q = (lo + hi) / 2.0 / len(b)                          # mid-rank empirical CDF in [0, 1]
    out[ok] = np.quantile(a, np.clip(q, 0, 1), method="linear")
    return out


def main(exp_id):
    if any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    cfg, rec, X, y, Xt, Xu, ids, tids, uids, folds, cat_cols, classes = frames()
    num = [c for c in X.columns if c not in cat_cols and pd.api.types.is_numeric_dtype(X[c])]
    Xm = Xt.copy()
    t0 = time.time()
    for c in num:
        Xm[c] = quantile_map(X[c].to_numpy(dtype=float), np.r_[Xt[c].to_numpy(dtype=float), Xu[c].to_numpy(dtype=float)],
                             Xt[c].to_numpy(dtype=float)).astype(X[c].dtype if X[c].dtype.kind == "f" else float)
    print(f"mapped {len(num)} numeric test columns ({time.time() - t0:.0f}s)", flush=True)
    m = cfg["model"]
    oof, test = np.zeros((len(y), 18)), np.zeros((len(Xt), 18))
    for k in range(5):
        tr = folds.row_idx[folds.fold != k].to_numpy()
        va = folds.row_idx[folds.fold == k].to_numpy()
        pv, (pt,), _ = fit_predict(m["name"], "multiclass", m.get("params"), 18, cfg["seed"],
                                   m.get("num_boost_round", 5000), m.get("early_stopping_rounds", 200), cat_cols,
                                   X.iloc[tr], y[tr], X.iloc[va], y[va], [Xm])
        oof[va], test = pv, test + pt / 5
    _, o, _ = load(E001)
    pc = [c for c in o.columns if c.startswith("p_")]
    d = float(np.abs(o.set_index("id").loc[ids, pc].to_numpy() - oof).max())
    print(f"OOF vs {E001}: max |diff| {d:.2e}", flush=True)
    if d > 0:
        raise SystemExit("e001 fold models not reproduced")
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": ids}), pd.DataFrame(oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": tids}), pd.DataFrame(test, columns=pc)], axis=1).to_parquet(te_path, index=False)
    c = copy.deepcopy(cfg)
    c["exp_id"] = exp_id
    r = {"exp_id": exp_id, "round": "round2", **run_metadata(), "hypothesis": "e001 with within-sea quantile mapping of "
         "every numeric test feature onto the Arabian Sea distribution (Bay of Bengal reference = 25k unlabelled + "
         "15k test ships, no labels); OOF identical to e001", "model": "lgbm", "model_params": m.get("params"),
         "features": [], "n_features": int(X.shape[1]), "validation": rec["validation"], "fold_key": rec["fold_key"],
         "seeds": [cfg["seed"]], "metric": "f1_macro", "greater_is_better": True, "fold_scores": rec["fold_scores"],
         "cv_mean": rec["cv_mean"], "cv_std": rec["cv_std"], "oof_score": fast_f1(y, oof.argmax(1), 18),
         "holdout_score": None, "classes": rec["classes"], "config": c, "base_exp": E001, "mapped_columns": len(num),
         "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}}
    append_jsonl(run_cv.REGISTRY, r)
    cl = np.array(classes)
    _, _, t = load(E001)
    base_t = t.set_index("id").loc[tids, pc].to_numpy()
    j = list(cl).index("research_survey")
    print(f"{exp_id}: test argmax changed vs e001 {100 * (test.argmax(1) != base_t.argmax(1)).mean():.1f}% | "
          f"mean p(research) test {100 * test[:, j].mean():.2f}% (e001 {100 * base_t[:, j].mean():.2f}%, OOF "
          f"{100 * oof[:, j].mean():.2f}%)")


if __name__ == "__main__":
    main(sys.argv[1])
