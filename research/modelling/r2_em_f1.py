"""Round 2 submission011 (user, 12 Dec ~08:35): EM label-shift adaptation + direct expected macro-F1 decisions.

Starts from submission009's raw (un-multiplied) blend: families [t3_gbdt | STU3 | SEQ5] with submission009's registered
family weights (final weights on test, the fold weights on each held-out fold), no Arabian Sea class weights.
  1. EM label shift (Saerens, Latinne & Decaestecker 2002) with a damped M-step: pi <- (mean_x P_t(y|x) + LAM * pi_s) /
     (1 + LAM) (a Dirichlet / MAP update toward the source prior), and the ratio pi / pi_s clipped to [RMIN, RMAX] so
     rare classes can neither collapse nor explode. pi_s = mean blend posterior on the source rows (the prior the blend
     is calibrated to).
  2. Tab 2 pair smoothing (lam 0.5) of the adapted posteriors (same-fold partners on OOF rows, test-test on test).
  3. Decision: class multipliers m by coordinate ascent on the plug-in EXPECTED macro-F1 under the adapted posteriors,
     F1_c = 2 sum_{d(x)=c} P(x,c) / (#{d(x)=c} + sum_x P(x,c)), d(x) = argmax_c P(x,c) m_c, subject to every class
     share in [MIN_SHARE, MAX_SHARE] (start: a feasible band-controlled point). No labels are used.
The same unsupervised procedure runs on each held-out fold with the training folds as the source: that score is the
only cross-validation this decision rule admits (reported as the design's nested score).
"""
from __future__ import annotations

import time

import numpy as np

from research.modelling import xwt_ensemble as X
from src import run_cv
from src.ensemble.nested_blend_cw import fast_f1
from src.utils import core

LAM, RMIN, RMAX = 1.0, 0.25, 4.0
MAX_SHARE, MIN_SHARE = 15.0, 0.3
DELTAS = (0.8, -0.8, 0.4, -0.4, 0.2, -0.2, 0.1, -0.1, 0.05, -0.05)


def em_adapt(P, pi_s, lam=LAM, rmin=RMIN, rmax=RMAX, iters=2000, tol=1e-12):
    pi = pi_s.copy()
    for it in range(iters):
        W = P * (pi / pi_s)
        Pt = W / W.sum(1, keepdims=True)
        new = (Pt.mean(0) + lam * pi_s) / (1.0 + lam)
        new = pi_s * np.clip(new / pi_s, rmin, rmax)
        new = new / new.sum()
        done = np.abs(new - pi).max() < tol
        pi = new
        if done:
            break
    W = P * (pi / pi_s)
    return W / W.sum(1, keepdims=True), pi, it + 1


def _shares(pred, K):
    return np.bincount(pred, minlength=K) / len(pred) * 100


def _feasible(pred, K):
    s = _shares(pred, K)
    return bool(s.max() <= MAX_SHARE + 1e-9 and s.min() >= MIN_SHARE - 1e-9)


def expected_macro_f1(P, pred, T):
    K = P.shape[1]
    n = np.bincount(pred, minlength=K)
    S = np.bincount(pred, weights=P[np.arange(len(P)), pred], minlength=K)
    den = n + T
    return float(np.mean(np.where(den > 0, 2.0 * S / np.maximum(den, 1e-12), 0.0)))


def feasible_start(logP, iters=5000, step=0.1):
    """Band control on all classes (MIN_SHARE..MAX_SHARE), multiplicative, damped; returns log multipliers."""
    K = logP.shape[1]
    logm = np.zeros(K)
    for _ in range(iters):
        s = _shares((logP + logm).argmax(1), K)
        over, under = s > MAX_SHARE, s < MIN_SHARE
        if not (over.any() or under.any()):
            break
        logm[over] += step * np.log(0.98 * MAX_SHARE / s[over])
        logm[under] += step * np.log(1.02 * MIN_SHARE / np.maximum(s[under], 0.005))
    return logm


def decide(P, max_sweeps=40):
    K = P.shape[1]
    logP = np.log(np.clip(P, 1e-300, None))
    T = P.sum(0)
    logm = feasible_start(logP)
    pred = (logP + logm).argmax(1)
    if not _feasible(pred, K):
        raise SystemExit("no feasible starting point for the expected-F1 search")
    best = expected_macro_f1(P, pred, T)
    for sweep in range(max_sweeps):
        improved = False
        for c in range(K):
            for d in DELTAS:
                cand = logm.copy()
                cand[c] += d
                pr = (logP + cand).argmax(1)
                if not _feasible(pr, K):
                    continue
                v = expected_macro_f1(P, pr, T)
                if v > best + 1e-12:
                    best, logm, improved = v, cand, True
        if not improved:
            break
    return np.exp(logm), best, sweep + 1


def evaluate(design):
    from research.modelling import xwt_submit as S
    t0 = time.time()
    D = X._data()
    y, fo = D["y"], D["fold"]
    rec = [r for r in core.read_jsonl(run_cv.REGISTRY) if r["exp_id"] == "r2_e084_probe9_sub8_r65_u35"][-1]
    wfin, wfold = rec["family_weights"], rec["fold_family_weights"]
    F, FT = X._fams(design, "oof"), X._fams(design, "test")
    K = F[0].shape[1]
    # 1. EM on each held-out fold (source = training folds) and on test (source = all training rows)
    Pt_oof, pis = np.zeros((len(y), K)), {}
    for k in range(5):
        va = fo == k
        B = sum(w * f for w, f in zip(wfold[k], F))
        Pt_oof[va], pis[k], _ = em_adapt(B[va], B[~va].mean(0))
    Ball = sum(w * f for w, f in zip(wfin, F))
    BT = sum(w * f for w, f in zip(wfin, FT))
    Pt_te, pi_t, n_it = em_adapt(BT, Ball.mean(0))
    cl = [str(c) for c in D["classes"]]
    print("EM test prior / source prior: " + ", ".join(f"{c} {a * 100:.2f}/{b * 100:.2f}" for c, a, b in
          zip(cl, pi_t, Ball.mean(0))) + f" ({n_it} iterations)", flush=True)
    # 2. pair smoothing (same-fold partners on OOF rows, test-test on test)
    lam = float(X.DESIGNS[design].get("lam", 0.0))
    if lam > 0:
        R0 = S.pairsmooth(dict(adj=Pt_oof, test_adj=Pt_te, pred=Pt_oof.argmax(1), test_pred=Pt_te.argmax(1),
                               design=design), lam)
        Pt_oof, Pt_te = R0["adj"], R0["test_adj"]
    # 3. expected macro-F1 decisions, per held-out fold and on test
    pred, adj, per, fold_m = np.zeros(len(y), dtype=int), np.zeros((len(y), K)), [], []
    for k in range(5):
        va = fo == k
        m, ef1, sw = decide(Pt_oof[va])
        M = Pt_oof[va] * m
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
        fold_m.append(m)
        print(f"fold {k}: expected macro-F1 {ef1:.4f} -> true held-out macro-F1 {per[-1]:.4f} ({sw} sweeps)", flush=True)
    m, ef1, sw = decide(Pt_te)
    MT = Pt_te * m
    print(f"test: expected macro-F1 {ef1:.4f} ({sw} sweeps)", flush=True)
    return {"design": design, "score": fast_f1(y, pred, K), "per": np.array(per), "pred": pred, "adj": adj,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1), "weights": tuple(wfin), "cw": m,
            "fold_weights": [tuple(w) for w in wfold], "n_combos": 1, "secs": time.time() - t0,
            "em_prior_test": pi_t.tolist(), "expected_f1_test": ef1}
