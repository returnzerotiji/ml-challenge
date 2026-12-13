"""Round 2 submission012 (user, 12 Dec ~08:35): per-class L2 meta-stacker with class-specific model weights.

For every class c: z_c(x) = b_c + sum_j a_cj * log p_j(x, c) over the members (Tab 3 aligned GBDT, e071, e074, e076 and
the five earlier sequence nets), softmax over the 18 classes. Fitted by L-BFGS on the multinomial log-loss with an L2
penalty (rho / 2) * sum (a_cj - 1/J)^2 that pulls every class toward equal model weights (a geometric-mean blend); b_c
is free. Strictly inside the folds: for outer fold k the stacker and the macro-F1 class weights (fit_w_fast on the
stacker's training-fold predictions; 18 x (J + 1) parameters, strongly regularised) see only the other four folds.
The result then goes through submission009's settings (pair smoothing lam 0.5, test-only caps) in xwt_submit.evaluate.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from research.modelling import xwt_ensemble as X
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fast_f1


def _logs(D, members, split):
    return np.stack([np.log(np.clip(D[f"{m}__{split}"], 1e-6, None)) for m in members], axis=1)   # n x J x K


def fit(L, y, rho, K):
    n, J, _ = L.shape
    Y = np.eye(K)[y]
    a0 = np.full((K, J), 1.0 / J)

    def f(theta):
        A, b = theta[:K * J].reshape(K, J), theta[K * J:]
        z = np.einsum("njk,kj->nk", L, A) + b
        z -= z.max(1, keepdims=True)
        Q = np.exp(z)
        Q /= Q.sum(1, keepdims=True)
        loss = -np.log(np.clip(Q[np.arange(n), y], 1e-300, None)).mean() + 0.5 * rho * ((A - a0) ** 2).sum()
        G = (Q - Y) / n
        gA = np.einsum("nk,njk->kj", G, L) + rho * (A - a0)
        return loss, np.r_[gA.ravel(), G.sum(0)]

    res = minimize(f, np.r_[a0.ravel(), np.zeros(K)], jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-9})
    return res.x[:K * J].reshape(K, J), res.x[K * J:], res


def predict(L, A, b):
    z = np.einsum("njk,kj->nk", L, A) + b
    z -= z.max(1, keepdims=True)
    Q = np.exp(z)
    return Q / Q.sum(1, keepdims=True)


def evaluate(design):
    t0 = time.time()
    D = X._data()
    y, fo = D["y"], D["fold"]
    spec = X.DESIGNS[design]
    members = [m for f in spec["fam"] for m in f]
    rho = float(spec["stack"]["rho"])
    L, LT = _logs(D, members, "oof"), _logs(D, members, "test")
    K = L.shape[2]
    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros((len(y), K)), []
    for k in range(5):
        tr, va = fo != k, fo == k
        A, b, res = fit(L[tr], y[tr], rho, K)
        w, _ = fit_w_fast(predict(L[tr], A, b), y[tr], K)
        M = predict(L[va], A, b) * w
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
        print(f"stack rho {rho} fold {k}: {per[-1]:.4f} (L-BFGS {res.nit} it, weight range "
              f"{A.min():.3f}..{A.max():.3f})", flush=True)
    A, b, res = fit(L, y, rho, K)
    w, _ = fit_w_fast(predict(L, A, b), y, K)
    MT = predict(LT, A, b) * w
    cl = [str(c) for c in D["classes"]]
    top = {cl[c]: members[int(A[c].argmax())] for c in range(K)}
    print(f"stack rho {rho}: strongest member per class {top}", flush=True)
    return {"design": design, "score": fast_f1(y, pred, K), "per": np.array(per), "pred": pred, "adj": adj,
            "test_adj": MT / MT.sum(1, keepdims=True), "test_pred": MT.argmax(1), "weights": tuple(A.mean(0)),
            "cw": w, "fold_weights": [tuple(A.mean(0))] * 5, "n_combos": 1, "secs": time.time() - t0,
            "stack_A": A.tolist(), "stack_b": b.tolist(), "stack_members": members}
