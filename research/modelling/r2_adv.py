"""Round 2 final cascade, stage 3 (user, 12 Dec ~09:05): Bay-of-Bengal importance weights for submission009's multipliers.

A 5-fold adversarial LightGBM (Arabian Sea train rows = 0 vs the 40,000 Bay of Bengal rows = 1: 25,000 unlabelled + 15,000
test inputs, Tab 3's V7 features, no class labels) gives every Arabian Sea ship w_i = P(BB|x_i) / P(AS|x_i), clipped to
[0.2, 5.0]. Only submission009's 18 class multipliers are re-fitted: coordinate ascent on the w-weighted macro-F1 of the
Arabian Sea OOF rows of submission009's raw blend (registered fold / final family weights), started from the unweighted
fit_w_fast solution. Nested per fold (training folds only); the reported nested score is the plain held-out macro-F1.
"""
from __future__ import annotations

import time

import numpy as np

from research.modelling import xwt_ensemble as X
from research.modelling.r2_tabdiv import data
from src import run_cv
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fast_f1
from src.utils import core

LGB_ADV = dict(objective="binary", learning_rate=.05, num_leaves=31, min_child_samples=50, feature_fraction=.5,
               bagging_fraction=.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=6, deterministic=True,
               force_col_wise=True, seed=42)
DELTAS = (0.4, -0.4, 0.2, -0.2, 0.1, -0.1, 0.05, -0.05)


def importance_weights():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    tr, te, un, y, fo, ids, tids, cl = data()
    A = np.vstack([tr.to_numpy(np.float64), un[tr.columns].to_numpy(np.float64), te.to_numpy(np.float64)])
    d = np.r_[np.zeros(len(tr)), np.ones(len(un) + len(te))].astype(int)
    p = np.zeros(len(d))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(A, d):
        p[b] = lgb.train(LGB_ADV, lgb.Dataset(A[a], label=d[a]), num_boost_round=200).predict(A[b])
    pa = np.clip(p[:len(tr)], 1e-6, 1 - 1e-6)
    w = np.clip(pa / (1 - pa), 0.2, 5.0)
    print(f"adversarial AUC {roc_auc_score(d, p):.4f}; AS weights: min {w.min():.2f}, median {np.median(w):.2f}, "
          f"max {w.max():.2f}, share at the 0.2 floor {(w <= 0.2 + 1e-12).mean() * 100:.1f}%, at the 5.0 cap "
          f"{(w >= 5.0 - 1e-12).mean() * 100:.1f}%", flush=True)
    return w


def wf1(y, pred, w, K=18):
    tp = np.bincount(y[pred == y], weights=w[pred == y], minlength=K)
    pp = np.bincount(pred, weights=w, minlength=K)
    tt = np.bincount(y, weights=w, minlength=K)
    den = pp + tt
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)))


def fit_weighted(B, y, w, sweeps=15):
    m0, _ = fit_w_fast(B, y, 18)
    logB, logm = np.log(np.clip(B, 1e-300, None)), np.log(m0)
    best = wf1(y, (logB + logm).argmax(1), w)
    for _ in range(sweeps):
        improved = False
        for c in range(18):
            for dlt in DELTAS:
                cand = logm.copy()
                cand[c] += dlt
                v = wf1(y, (logB + cand).argmax(1), w)
                if v > best + 1e-12:
                    best, logm, improved = v, cand, True
        if not improved:
            break
    return np.exp(logm), best


def evaluate(design):
    t0 = time.time()
    D = X._data()
    y, fo = D["y"], D["fold"]
    rec = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "r2_e084_probe9_sub8_r65_u35"][-1]
    wfin, wfold = rec["family_weights"], rec["fold_family_weights"]
    F, FT = X._fams(design, "oof"), X._fams(design, "test")
    w = importance_weights()
    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros((len(y), 18)), []
    for k in range(5):
        tr, va = fo != k, fo == k
        B = sum(a * f for a, f in zip(wfold[k], F))
        m, _ = fit_weighted(B[tr], y[tr], w[tr])
        M = B[va] * m
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], 18))
        print(f"fold {k}: held-out macro-F1 {per[-1]:.4f}", flush=True)
    Ball = sum(a * f for a, f in zip(wfin, F))
    m, wbest = fit_weighted(Ball, y, w)
    MT = sum(a * f for a, f in zip(wfin, FT)) * m
    return {"design": design, "score": fast_f1(y, pred, 18), "per": np.array(per), "pred": pred, "adj": adj,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1), "weights": tuple(wfin), "cw": m,
            "fold_weights": [tuple(x) for x in wfold], "n_combos": 1, "secs": time.time() - t0}
