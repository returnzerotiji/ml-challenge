"""Round 2 Wave 1: nested post-processing rules and blends on existing OOF/test probabilities.

  python -m research.modelling.r2_wave1 <mode>
  A1 capped   : class multipliers restricted to [0.5, 2] (coordinate ascent, 25-point grid), blend alpha nested
  A2 temp     : per-member temperature (p^(1/T), T in {0.7, 1, 1.4}) + alpha + standard class weights
  A3 geo      : geometric (log-space) blend + standard class weights
  A4 prior    : multipliers matching predicted class shares to the training-fold label shares (no F1 fitting)
  B3 blend3xgb: e001 + e012 + r2_e022_xgb_v4, simplex weights + standard class weights
  B2 blend2xgb: e012 + r2_e022_xgb_v4 (xgb replaces the LightGBM) + standard class weights
Every rule is fitted on 4 folds and scored on the 5th (nested); the test rule is fitted on all OOF rows.
KEEP only if nested >= 0.3665 AND no class > 18% of test predictions; a KEPT rule is registered (own nested OOF +
test artifacts). Aggregates only.
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.nested_blend_cw import ALPHAS, fast_f1, fit_w, load_members, simplex
from src.evaluation.decisions import record_decision
from src.utils import core

INCUMBENT, BAR, MAX_SHARE = 0.3645, 0.3665, 18.0
CAP_GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 25))


def fit_w_capped(P, y, K, n_pass=3):
    w = np.ones(K)
    best = fast_f1(y, (P * w).argmax(1), K)
    for _ in range(n_pass):
        improved = False
        for c in range(K):
            for g in CAP_GRID:
                w2 = w.copy()
                w2[c] = g
                s = fast_f1(y, (P * w2).argmax(1), K)
                if s > best + 1e-9:
                    best, w, improved = s, w2, True
        if not improved:
            break
    return w, best


def fit_prior(P, y, K, iters=60):
    target = np.bincount(y, minlength=K) / len(y)
    w = np.ones(K)
    for _ in range(iters):
        share = np.bincount((P * w).argmax(1), minlength=K) / len(y)
        w *= np.sqrt(target / np.maximum(share, 1e-4))
        w /= np.exp(np.log(w).mean())
    return w, fast_f1(y, (P * w).argmax(1), K)


def norm(M):
    return M / M.sum(1, keepdims=True)


def temp(P, T):
    return norm(np.power(np.clip(P, 1e-12, 1), 1.0 / T))


def make_rules(mode, n):
    if mode == "temp":
        combos = [(a, tg, tc) for a in ALPHAS for tg in (0.7, 1.0, 1.4) for tc in (0.7, 1.0, 1.4)]
        return combos, lambda Ps, c: (1 - c[0]) * temp(Ps[0], c[1]) + c[0] * temp(Ps[1], c[2])
    if mode == "geo":
        return list(ALPHAS), lambda Ps, a: norm(np.exp((1 - a) * np.log(np.clip(Ps[0], 1e-12, 1))
                                                       + a * np.log(np.clip(Ps[1], 1e-12, 1))))
    combos = simplex(n)
    return combos, lambda Ps, wts: sum(wj * Pj for wj, Pj in zip(wts, Ps))


def run(mode):
    spec = {"capped": (["r2_e001_lgbm_base", "r2_e012_seqnet"], fit_w_capped),
            "temp": (["r2_e001_lgbm_base", "r2_e012_seqnet"], fit_w),
            "geo": (["r2_e001_lgbm_base", "r2_e012_seqnet"], fit_w),
            "prior": (["r2_e001_lgbm_base", "r2_e012_seqnet"], fit_prior),
            "blend3xgb": (["r2_e001_lgbm_base", "r2_e012_seqnet", "r2_e022_xgb_v4"], fit_w),
            "blend2xgb": (["r2_e012_seqnet", "r2_e022_xgb_v4"], fit_w)}
    exps, fitter = spec[mode]
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(exps)
    K, cl = len(pc), np.array(recs[0]["classes"])
    combos, make = make_rules(mode, len(exps))

    def fit(Psub, yy):
        best = (-1.0, None, None)
        for c in combos:
            w, s = fitter(make(Psub, c), yy, K)
            if s > best[0] + 1e-12:
                best = (s, c, w)
        return best[1], best[2]

    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros_like(Ps[0]), []
    for k in sorted(set(fold_of)):
        tr, va = fold_of != k, fold_of == k
        c, w = fit([P[tr] for P in Ps], y[tr])
        M = make([P[va] for P in Ps], c) * w
        adj[va], pred[va] = norm(M), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
    score = fast_f1(y, pred, K)
    c_all, w_all = fit(Ps, y)
    T = norm(make(Ts, c_all) * w_all)
    mix = pd.Series(cl[T.argmax(1)]).value_counts(normalize=True) * 100
    top3 = ", ".join(f"{k} {v:.1f}%" for k, v in mix.head(3).items())
    keep = score >= BAR and mix.iloc[0] <= MAX_SHARE
    new_id = f"r2_w1_{mode}"
    print(f"RESULT|{mode}|{score:.4f}|{score - INCUMBENT:+.4f}|{top3}|{'KEEP' if keep else 'KILL'}|folds "
          f"{np.round(per, 4).tolist()}|rule {c_all}")
    if keep:
        id_col = recs[0]["config"]["data"]["id_col"]
        oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
        of = pd.concat([pd.DataFrame({id_col: ids}), pd.DataFrame(adj, columns=pc)], axis=1)
        of["y"] = y
        of.to_parquet(oof_path, index=False)
        te = t0[[id_col]].copy()
        te[pc] = T
        te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
        te.to_parquet(te_path, index=False)
        rec = copy.deepcopy({k: recs[0][k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                                     "validation", "config")})
        rec.update({"exp_id": new_id, **core.run_metadata(), "model": f"wave1_{mode}", "members": exps,
                    "rule": str(c_all), "class_weights": np.round(w_all, 4).tolist(),
                    "fold_scores": [{"repeat": 0, "fold": i, "score": float(s)} for i, s in enumerate(per)],
                    "oof_score": float(score), "nested_score": float(score), "cv_mean": float(np.mean(per)),
                    "cv_std": float(np.std(per, ddof=1)), "holdout_score": None,
                    "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)),
                                  "test": str(te_path.relative_to(core.ROOT))}})
        rec["config"]["exp_id"] = new_id
        core.append_jsonl(run_cv.REGISTRY, rec)
    record_decision(new_id, "KEPT" if keep else "KILLED",
                    f"wave1 {mode}: nested {score:.4f} (bar {BAR}), test max share {mix.iloc[0]:.1f}% (cap {MAX_SHARE}%)",
                    "round2")


if __name__ == "__main__":
    run(sys.argv[1])
