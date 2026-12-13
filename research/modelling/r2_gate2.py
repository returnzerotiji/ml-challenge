"""Overnight gate: nested blend + nested class weights of a new model with the incumbents (aggregates only).

Usage:  python -m research.modelling.r2_gate2 <new_exp> [<new_exp2> ...] [--final <new_id>]
For each new model prints RESULT lines for: GBDT e001 + new (2-way) and GBDT + CNN e012 + new (3-way). With
--final, evaluates GBDT + CNN + ALL given models as one ensemble against the SUBMISSION GATE and registers it on a
pass: nested >= 0.3685, better than the incumbent on >= 4/5 folds, max test class <= 18%, research_survey <= 16%.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.ensemble.nested_blend_cw import fast_f1, fit_full, load_members, nested_preds, register_multi, simplex

INC, INC_FOLDS = 0.3645, np.array([0.3473, 0.3664, 0.3885, 0.3592, 0.3522])
GATE, MAX_SHARE, MAX_RESEARCH = 0.3685, 18.0, 16.0


def evaluate(exps, step=0.1):
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(exps)
    K, cl = len(pc), np.array(recs[0]["classes"])
    combos = simplex(len(exps), step)
    pred, adj, per, chosen = nested_preds(Ps, y, fold_of, K, combos)
    score = fast_f1(y, pred, K)
    wts, w = fit_full(Ps, y, K, combos)
    mix = pd.Series(cl[(sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w).argmax(1)]).value_counts(normalize=True) * 100
    return dict(score=score, per=np.array(per), chosen=chosen, wts=wts, mix=mix, adj=adj, combos=combos)


def line(tag, r):
    better = int((r["per"] > INC_FOLDS + 1e-12).sum())
    top3 = ", ".join(f"{k} {v:.1f}%" for k, v in r["mix"].head(3).items())
    print(f"RESULT|{tag}|nested {r['score']:.4f}|delta {r['score'] - INC:+.4f}|folds>{better}/5 "
          f"{np.round(r['per'], 4).tolist()}|top3 {top3}|research {r['mix'].get('research_survey', 0):.1f}%|"
          f"weights {tuple(round(float(x), 2) for x in r['wts'])}")
    return better


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--final", default=None)
    ap.add_argument("--step", type=float, default=None, help="simplex step for --final (default 0.1 if <=3 members else 0.2)")
    a = ap.parse_args()
    if a.final:
        members = ["r2_e001_lgbm_base", "r2_e012_seqnet"] + a.exps
        r = evaluate(members, step=a.step or (0.1 if len(members) <= 3 else 0.2))
        better = line(f"FINAL {'+'.join(members)}", r)
        ok = (r["score"] >= GATE and better >= 4 and r["mix"].iloc[0] <= MAX_SHARE
              and r["mix"].get("research_survey", 0) <= MAX_RESEARCH)
        print(f"GATE|{'PASS' if ok else 'FAIL'}|nested {r['score']:.4f} (>= {GATE}), folds better {better}/5 (>= 4), "
              f"max share {r['mix'].iloc[0]:.1f}% (<= {MAX_SHARE}), research {r['mix'].get('research_survey', 0):.1f}% "
              f"(<= {MAX_RESEARCH})")
        if ok:
            register_multi(a.final, members, r["combos"], r["score"], r["per"], r["adj"],
                           note="overnight final ensemble; gate passed")
        return
    for e in a.exps:
        line(f"{e} + GBDT", evaluate(["r2_e001_lgbm_base", e]))
        line(f"{e} + GBDT + CNN", evaluate(["r2_e001_lgbm_base", "r2_e012_seqnet", e]))


if __name__ == "__main__":
    main()
