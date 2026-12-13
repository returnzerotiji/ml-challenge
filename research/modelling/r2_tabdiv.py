"""Round 2 final sprint (12 Dec ~08:46): tabular model diversity on Tab 3's exact V7 features.

Features: artifacts/tabdiv/v7_{train,test,unl}_r0.parquet, exported read-only from ../hack4hack-wt-shift with
research.tab3_shift.t43_gbdt7.prep7 (canonical replica r0, 169 columns; vessel_type / arche as category codes).
  xgb   XGBoost (hist, CPU, 6 threads, seed 42) on V7 r0; early stopping on the held-out fold (the repo convention, as e001)
  rank  LightGBM (Tab 3's V7A parameters, 130 rounds, seed 42, deterministic) on within-sea percentile ranks of the
        continuous V7 columns: training rows ranked among the 25,000 Arabian Sea rows, test rows among the 40,000 Bay of
        Bengal rows (25,000 unlabelled + 15,000 test inputs; no labels)
Same 5 folds (asserted against the canonical folds); test = mean of the five fold models.

  python -m research.modelling.r2_tabdiv xgb|rank <exp_id>
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from research.modelling import xwt_ensemble as X
from src import run_cv
from src.utils.core import ROOT, append_jsonl, read_jsonl, run_metadata

TD = ROOT / "artifacts/tabdiv"
CATS = ("vessel_type", "arche")
LGB_V7A = dict(objective="multiclass", num_class=18, learning_rate=.05, num_leaves=15, min_child_samples=40,
               feature_fraction=.4, bagging_fraction=.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=6,
               deterministic=True, force_col_wise=True, seed=42)
XGB = dict(objective="multi:softprob", num_class=18, tree_method="hist", max_depth=6, eta=0.1, subsample=0.8,
           colsample_bytree=0.5, min_child_weight=2, reg_lambda=1.0, nthread=6, seed=42, eval_metric="mlogloss")


def data():
    D = X._data()
    ids, tids, y, fo = D["ids"].astype(str), D["tids"].astype(str), D["y"], D["fold"]
    cl = [str(c) for c in D["classes"]]
    meta = np.load(TD / "v7_meta.npz")
    pos = pd.Series(np.arange(len(meta["ids"])), index=meta["ids"].astype(str)).loc[ids].to_numpy()
    y3 = meta["y"][pos]
    y3 = (np.array([cl.index(str(v)) for v in y3]) if y3.dtype.kind in "OUS"
          else np.array([cl.index(str(meta["classes"][v])) for v in y3]))
    if not (np.array_equal(y3, y) and np.array_equal(meta["fold"][pos], fo)):
        raise SystemExit("Tab 3 labels / folds differ from the canonical ones")
    tr = pd.read_parquet(TD / "v7_train_r0.parquet").loc[ids]
    te = pd.read_parquet(TD / "v7_test_r0.parquet").loc[tids]
    un = pd.read_parquet(TD / "v7_unl_r0.parquet")
    return tr, te, un, y, fo, ids, tids, cl


def fit_xgb(tr, te, y, fo):
    import xgboost as xgb
    oof, test, scores = np.zeros((len(y), 18)), np.zeros((len(te), 18)), []
    dte = xgb.DMatrix(te.to_numpy(np.float32))
    A = tr.to_numpy(np.float32)
    for k in range(5):
        t0 = time.time()
        trm, vam = fo != k, fo == k
        dtr, dva = xgb.DMatrix(A[trm], label=y[trm]), xgb.DMatrix(A[vam], label=y[vam])
        bst = xgb.train(XGB, dtr, 3000, evals=[(dva, "va")], early_stopping_rounds=50, verbose_eval=False)
        it = (0, bst.best_iteration + 1)
        oof[vam] = bst.predict(dva, iteration_range=it)
        test += bst.predict(dte, iteration_range=it) / 5
        scores.append(float(f1_score(y[vam], oof[vam].argmax(1), average="macro")))
        print(f"xgb fold {k}: {scores[-1]:.4f} ({bst.best_iteration + 1} rounds, {time.time() - t0:.0f}s)", flush=True)
    return oof, test, scores


def sea_ranks(tr, te, un):
    cont = [c for c in tr.columns if c not in CATS and tr[c].nunique() > 2]
    R, RT = tr.copy(), te.copy()
    R[cont] = tr[cont].rank(pct=True, method="average")
    bb = pd.concat([un[tr.columns], te])
    RT[cont] = bb[cont].rank(pct=True, method="average").iloc[len(un):].to_numpy()
    return R, RT, cont


def fit_rank(tr, te, un, y, fo):
    import lightgbm as lgb
    R, RT, cont = sea_ranks(tr, te, un)
    print(f"rank: {len(cont)} continuous columns ranked within sea", flush=True)
    oof, test, scores = np.zeros((len(y), 18)), np.zeros((len(te), 18)), []
    A, AT = R.to_numpy(np.float64), RT.to_numpy(np.float64)
    for k in range(5):
        t0 = time.time()
        trm, vam = fo != k, fo == k
        bst = lgb.train(LGB_V7A, lgb.Dataset(A[trm], label=y[trm]), num_boost_round=130)
        oof[vam] = bst.predict(A[vam])
        test += bst.predict(AT) / 5
        scores.append(float(f1_score(y[vam], oof[vam].argmax(1), average="macro")))
        print(f"rank fold {k}: {scores[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return oof, test, scores


def register(exp_id, oof, test, scores, y, ids, tids, model, note):
    if any(r["exp_id"] == exp_id for r in read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{exp_id} already in registry")
    base = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "r2_e001_lgbm_base"][-1]
    pc = [f"p_{i}" for i in range(18)]
    oof_path = ROOT / f"artifacts/oof/{exp_id}.parquet"
    of = pd.concat([pd.DataFrame({"id": ids}), pd.DataFrame(oof, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te_path = ROOT / f"experiments/predictions/{exp_id}_test.parquet"
    pd.concat([pd.DataFrame({"id": tids}), pd.DataFrame(test, columns=pc)], axis=1).to_parquet(te_path, index=False)
    rec = {k: base[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes", "validation")}
    fs = np.array(scores)
    rec.update({"exp_id": exp_id, **run_metadata(), "model": model, "hypothesis": note, "features": ["tab3_v7_r0"],
                "config": dict(base["config"], exp_id=exp_id),
                "fold_scores": [{"repeat": 0, "fold": k, "score": s} for k, s in enumerate(scores)],
                "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
                "oof_score": float(f1_score(y, oof.argmax(1), average="macro")), "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(ROOT)), "test": str(te_path.relative_to(ROOT))}})
    append_jsonl(run_cv.REGISTRY, rec)
    print(f"{exp_id}: OOF macro-F1 {rec['oof_score']:.4f} | folds {np.round(fs, 4).tolist()}", flush=True)


if __name__ == "__main__":
    kind, exp_id = sys.argv[1], sys.argv[2]
    tr, te, un, y, fo, ids, tids, cl = data()
    if kind == "xgb":
        o, t, s = fit_xgb(tr, te, y, fo)
        register(exp_id, o, t, s, y, ids, tids, "xgboost_hist",
                 "XGBoost (hist, seed 42) on Tab 3's exact V7 features (replica r0), same 5 folds")
    else:
        o, t, s = fit_rank(tr, te, un, y, fo)
        register(exp_id, o, t, s, y, ids, tids, "lgbm_searank",
                 "LightGBM (Tab 3 V7A params) on within-sea percentile ranks of the V7 continuous columns")
