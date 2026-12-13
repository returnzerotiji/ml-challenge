"""Round 2 final cascade, stage 2 (user, 12 Dec ~09:05): one-vs-rest binary specialists for the six rarest classes.

Features: Tab 3's exact V7 matrix + within-sea percentile ranks of its continuous columns (research/modelling/r2_tabdiv.py).
Per class c in RARE6: 5-fold binary LightGBM (is_unbalance, strong L2, 150 rounds, seed 42, deterministic), Platt-calibrated
inside the folds (fold k's calibrator is fitted on the OOF scores of the other four folds; test uses one fitted on all OOF
rows). The calibrated probability q_c replaces part of class c's column in submission009's raw blend (registered fold /
final family weights): P[:, c] <- (1 - a_c) P[:, c] + a_c q_c, rows renormalised, then nested class weights per fold
(fit_w_fast on the training folds). a_c in {0.15, 0.30, 0.50} is kept (others 0) when it raises class c's OOF F1 and the
overall nested score stays within 0.001 of a = 0 (user rule); per class the a with the best class-c F1 among those.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from research.modelling import xwt_ensemble as X
from research.modelling.r2_tabdiv import data, sea_ranks
from src import run_cv
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fast_f1
from src.utils import core

RARE6 = ("identity_swap", "fuel_transfer", "rescue_assist", "catch_transshipment", "gps_spoofing", "sanctions_tanker")
ALPHAS = (0.15, 0.30, 0.50)
LGB_BIN = dict(objective="binary", learning_rate=.05, num_leaves=15, min_child_samples=40, feature_fraction=.4,
               bagging_fraction=.7, bagging_freq=1, lambda_l2=10.0, is_unbalance=True, verbose=-1, num_threads=6,
               deterministic=True, force_col_wise=True, seed=42)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


_Q: dict = {}


def specialists(y, fo, cl, classes=RARE6):
    import lightgbm as lgb
    if all(c in _Q for c in classes):
        return {c: _Q[c][0] for c in classes}, {c: _Q[c][1] for c in classes}
    tr, te, un, y_, fo_, ids, tids, _ = data()
    R, RT, cont = sea_ranks(tr, te, un)
    A = np.hstack([tr.to_numpy(np.float64), R[cont].to_numpy(np.float64)])
    AT = np.hstack([te.to_numpy(np.float64), RT[cont].to_numpy(np.float64)])
    Q, QT = {}, {}
    for c in classes:
        if c in _Q:
            Q[c], QT[c] = _Q[c]
            continue
        j = cl.index(c)
        yb = (y == j).astype(int)
        raw, rawT = np.zeros(len(y)), np.zeros(len(AT))
        for k in range(5):
            trm, vam = fo != k, fo == k
            bst = lgb.train(LGB_BIN, lgb.Dataset(A[trm], label=yb[trm]), num_boost_round=150)
            raw[vam] = bst.predict(A[vam])
            rawT += bst.predict(AT) / 5
        q = np.zeros(len(y))
        for k in range(5):
            trm, vam = fo != k, fo == k
            lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(raw[trm])[:, None], yb[trm])
            q[vam] = lr.predict_proba(_logit(raw[vam])[:, None])[:, 1]
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(raw)[:, None], yb)
        Q[c], QT[c] = q, lr.predict_proba(_logit(rawT)[:, None])[:, 1]
        _Q[c] = (Q[c], QT[c])
        f_spec = f1_score(yb, (q >= 0.5).astype(int))
        print(f"specialist {c}: positives {yb.sum()}, calibrated OOF F1 at 0.5 = {f_spec:.3f}", flush=True)
    return Q, QT


def _apply(B, q_cols, alphas, cl):
    P = B.copy()
    for c, a in alphas.items():
        if a > 0:
            j = cl.index(c)
            P[:, j] = (1 - a) * P[:, j] + a * q_cols[c]
    return P / P.sum(1, keepdims=True)


def _nested(Bs, Q, alphas, y, fo, cl):
    pred, adj = np.zeros(len(y), dtype=int), np.zeros((len(y), 18))
    for k in range(5):
        P = _apply(Bs[k], Q, alphas, cl)
        tr, va = fo != k, fo == k
        w, _ = fit_w_fast(P[tr], y[tr], 18)
        M = P[va] * w
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
    return pred, adj


def evaluate(design):
    t0 = time.time()
    D = X._data()
    y, fo = D["y"], D["fold"]
    cl = [str(c) for c in D["classes"]]
    rec = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "r2_e084_probe9_sub8_r65_u35"][-1]
    wfin, wfold = rec["family_weights"], rec["fold_family_weights"]
    spec = X.DESIGNS[design]
    classes = tuple(spec.get("ovr_classes", RARE6))
    F, FT = X._fams(design, "oof"), X._fams(design, "test")
    Bs = [sum(w * f for w, f in zip(wfold[k], F)) for k in range(5)]
    BT = sum(w * f for w, f in zip(wfin, FT))
    Ball = sum(w * f for w, f in zip(wfin, F))
    if "extra" in spec:                               # an extra member blended into submission009's matrix at weight b
        E, b = np.load(spec["extra"]["npz"]), float(spec["extra"]["b"])
        Bs = [(1 - b) * B + b * E["oof"] for B in Bs]
        BT, Ball = (1 - b) * BT + b * E["test"], (1 - b) * Ball + b * E["oof"]
    Q, QT = specialists(y, fo, cl, classes)
    zero = {c: 0.0 for c in classes}
    p0, _ = _nested(Bs, Q, zero, y, fo, cl)
    base, base_c = fast_f1(y, p0, 18), f1_score(y, p0, average=None, labels=range(18))
    print(f"alpha = 0: nested {base:.4f} (submission009's rule before smoothing)", flush=True)
    chosen = dict(zero)
    for c in (() if "ovr_fixed" in spec else classes):
        j, best = cl.index(c), None
        for a in ALPHAS:
            p, _ = _nested(Bs, Q, dict(zero, **{c: a}), y, fo, cl)
            s, fc = fast_f1(y, p, 18), f1_score(y, p, average=None, labels=range(18))[j]
            print(f"  {c} alpha {a}: class F1 {fc:.4f} (alpha 0: {base_c[j]:.4f}), nested {s:.4f}", flush=True)
            if fc > base_c[j] + 1e-12 and s >= base - 0.001 and (best is None or fc > best[1] + 1e-12):
                best = (a, fc)
        chosen[c] = best[0] if best else 0.0
    if "ovr_fixed" in spec:
        chosen = dict(spec["ovr_fixed"])
    print(f"chosen alphas {chosen}", flush=True)
    pred, adj = _nested(Bs, Q, chosen, y, fo, cl)
    per = [fast_f1(y[fo == k], pred[fo == k], 18) for k in range(5)]
    P_all = _apply(Ball, Q, chosen, cl)
    w, _ = fit_w_fast(P_all, y, 18)
    MT = _apply(BT, QT, chosen, cl) * w
    s9 = pd.read_csv(core.ROOT / "submissions/round2/submission009.csv", dtype=str).label
    return {"design": design, "score": fast_f1(y, pred, 18), "per": np.array(per), "pred": pred, "adj": adj,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1), "weights": tuple(wfin), "cw": w,
            "fold_weights": [tuple(x) for x in wfold], "n_combos": 1, "secs": time.time() - t0,
            "alphas": chosen, "n_improved": int(sum(a > 0 for a in chosen.values())),
            "rare_sub9_counts": {c: int((s9 == c).sum()) for c in classes}}
