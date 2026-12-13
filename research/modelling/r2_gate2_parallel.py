"""Parallel version of `r2_gate2 --final` (identical computation: per-fold rule search + full-OOF rule, one process
each). Usage: python -m research.modelling.r2_gate2_parallel <new_id> <step> <exp> [<exp> ...]   (GBDT + CNN prepended)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.ensemble.nested_blend_cw import fast_f1, fit_w, load_members, register_multi, simplex
from research.modelling.r2_gate2 import GATE, INC, INC_FOLDS, MAX_RESEARCH, MAX_SHARE


def _task(args):
    members, step, k = args
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(members)
    K = len(pc)
    rows = fold_of != k if k >= 0 else np.ones(len(y), dtype=bool)
    best = (-1.0, None, None)
    for wts in simplex(len(members), step):
        w, s = fit_w(sum(wj * Pj[rows] for wj, Pj in zip(wts, Ps)), y[rows], K)
        if s > best[0] + 1e-12:
            best = (s, wts, w)
    return k, best[1], best[2]


def main(new_id, step, exps):
    members = ["r2_e001_lgbm_base", "r2_e012_seqnet"] + exps
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = {k: (wts, w) for k, wts, w in ex.map(_task, [(members, step, k) for k in (-1, 0, 1, 2, 3, 4)])}
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(members)
    K, cl = len(pc), np.array(recs[0]["classes"])
    pred, adj, per = np.zeros(len(y), dtype=int), np.zeros_like(Ps[0]), []
    for k in range(5):
        va = fold_of == k
        wts, w = res[k]
        M = sum(wj * Pj[va] for wj, Pj in zip(wts, Ps)) * w
        adj[va], pred[va] = M / M.sum(1, keepdims=True), M.argmax(1)
        per.append(fast_f1(y[va], pred[va], K))
    score, per = fast_f1(y, pred, K), np.array(per)
    wts, w = res[-1]
    mix = pd.Series(cl[(sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w).argmax(1)]).value_counts(normalize=True) * 100
    better = int((per > INC_FOLDS + 1e-12).sum())
    top3 = ", ".join(f"{c} {v:.1f}%" for c, v in mix.head(3).items())
    print(f"RESULT|FINAL {'+'.join(members)}|nested {score:.4f}|delta {score - INC:+.4f}|folds>{better}/5 "
          f"{np.round(per, 4).tolist()}|top3 {top3}|research {mix.get('research_survey', 0):.1f}%|weights "
          f"{tuple(round(float(x), 2) for x in wts)}|per-fold weights {[tuple(round(float(x), 2) for x in res[k][0]) for k in range(5)]}")
    ok = score >= GATE and better >= 4 and mix.iloc[0] <= MAX_SHARE and mix.get("research_survey", 0) <= MAX_RESEARCH
    print(f"GATE|{'PASS' if ok else 'FAIL'}|nested {score:.4f} (>= {GATE}), folds better {better}/5 (>= 4), max share "
          f"{mix.iloc[0]:.1f}% (<= {MAX_SHARE}), research {mix.get('research_survey', 0):.1f}% (<= {MAX_RESEARCH})")
    if ok:
        register_multi(new_id, members, simplex(len(members), step), score, per, adj,
                       note="overnight final ensemble (parallel gate); gate passed")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3:])
