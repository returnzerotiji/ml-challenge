"""Round 2 candidates on top of the submission003 blend (nested, aggregates only; registers only on a pass).

  python -m research.modelling.r2_candidates cw-refine      # Candidate 2: refined class-weight search, bar 0.3695
  python -m research.modelling.r2_candidates three-way      # Candidate 1: e001 + e012 + e015 GRU, bar 0.3725
  python -m research.modelling.r2_candidates cnn3           # 3-seed CNN average (e012+e018+e019) + GBDT, bar 0.3685
Both: nested macro-F1 per fold, verdict vs the pre-declared bar, test max class share (blowup check <= 20%).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.ensemble.nested_blend_cw import (fast_f1, fit_full, fit_w_refined, load_members, nested_preds,
                                          register_multi, simplex)
from src.evaluation.decisions import record_decision

INCUMBENT = 0.3645


def evaluate(new_id, exps, bar, fitter=None, label="", record=True):
    """record=False: read-only view (no registry record, no decision), e.g. to recompute the incumbent."""
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(exps)
    K = len(pc)
    cl = np.array(recs[0]["classes"])
    combos = simplex(len(exps))
    pred, adj, per, chosen = nested_preds(Ps, y, fold_of, K, combos, fitter=fitter)
    score = fast_f1(y, pred, K)
    wts, w = fit_full(Ps, y, K, combos, fitter)
    tp = cl[(sum(wj * Tj for wj, Tj in zip(wts, Ts)) * w).argmax(1)]
    mix = pd.Series(tp).value_counts(normalize=True) * 100
    passed = score >= bar and mix.iloc[0] <= 20.0
    print(f"{label}: nested {score:.4f} (delta vs {INCUMBENT} = {score - INCUMBENT:+.4f}) | folds "
          f"{np.round(per, 4).tolist()} | member weights per fold {chosen}")
    print(f"   full-OOF rule: member weights {tuple(round(float(x), 2) for x in wts)}; test max class {mix.index[0]} "
          f"{mix.iloc[0]:.2f}% | research_survey {mix.get('research_survey', 0):.2f}% | trawling {mix.get('trawling', 0):.2f}%")
    print(f"   BAR {bar:.4f} and max share <= 20% -> {'PASS' if passed else 'KILLED'}")
    evaluate.last = {"pred": pred, "y": y, "classes": cl, "test_labels": tp}
    if not record:
        return score, passed
    if passed:
        register_multi(new_id, exps, combos, score, per, adj, fitter, note=label)
        record_decision(new_id, "KEPT", f"{label}: nested {score:.4f} >= {bar}", "round2")
    else:
        record_decision(new_id, "KILLED", f"{label}: nested {score:.4f} vs bar {bar} (max test share {mix.iloc[0]:.1f}%)",
                        "round2")
    return score, passed


BOTTOM = ["identity_swap", "mpa_fishing", "research_survey", "rescue_assist", "unlicensed_fishing"]


def class_report(tag, last):
    from sklearn.metrics import f1_score
    cl, y, pred, tl = last["classes"], last["y"], last["pred"], last["test_labels"]
    K = len(cl)
    f1 = f1_score(y, pred, labels=range(K), average=None, zero_division=0)
    oof_sh = np.bincount(pred, minlength=K) / len(pred) * 100
    te_sh = pd.Series(tl).value_counts(normalize=True).reindex(cl).fillna(0).to_numpy() * 100
    return pd.DataFrame({f"{tag}_F1": f1, f"{tag}_oof_%": oof_sh, f"{tag}_test_%": te_sh,
                         f"{tag}_test/oof": te_sh / np.maximum(oof_sh, 0.01)}, index=cl)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "cnn3":
        from src.ensemble.average import run as average
        from src.utils.core import read_jsonl
        from src import run_cv
        if not any(r["exp_id"] == "r2_e020_seqnet_avg3" for r in read_jsonl(run_cv.REGISTRY)):
            average("r2_e020_seqnet_avg3", ["r2_e012_seqnet", "r2_e018_seqnet_s142", "r2_e019_seqnet_s242"])
        evaluate("incumbent_view", ["r2_e001_lgbm_base", "r2_e012_seqnet"], INCUMBENT,
                 label="incumbent (e001 + e012) recomputed", record=False)
        inc = class_report("inc", evaluate.last)
        evaluate("r2_e021_blend_gbdt_cnn3_cw", ["r2_e001_lgbm_base", "r2_e020_seqnet_avg3"], INCUMBENT + 0.0040,
                 label="3-seed CNN average + GBDT + nested class weights")
        new = class_report("new", evaluate.last)
        t = pd.concat([inc, new], axis=1)
        print()
        print("bottom classes:")
        print(t.loc[BOTTOM, ["inc_F1", "new_F1", "inc_test/oof", "new_test/oof"]].round(3).to_string())
        print()
        print("all classes, test-to-OOF predicted share (new rule):")
        print(t[["new_F1", "new_oof_%", "new_test_%", "new_test/oof"]].round(3).sort_values("new_test/oof", ascending=False).to_string())
        sys.exit(0)
    if which == "cw-refine":
        evaluate("r2_e016_blend_cwrefined", ["r2_e001_lgbm_base", "r2_e012_seqnet"], INCUMBENT + 0.0050,
                 fitter=fit_w_refined, label="Candidate 2 refined class-weight search (0.1-30x49, 8 passes, 3 restarts)")
    elif which == "three-way":
        evaluate("r2_e017_blend3_gru", ["r2_e001_lgbm_base", "r2_e012_seqnet", "r2_e015_gru"], INCUMBENT + 0.0080,
                 label="Candidate 1 3-way blend GBDT + CNN + BiGRU")
