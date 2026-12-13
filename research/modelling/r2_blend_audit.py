"""Error / class audit of a nested blend + class-weight rule (aggregates only).

Usage:  python -m research.modelling.r2_blend_audit r2_e001_lgbm_base r2_e012_seqnet [--test-sub submission003]
Recomputes the nested predictions exactly (src.ensemble.nested_blend_cw.nested_preds), then prints per-class F1 /
precision / recall, the biggest confusion pairs, and nested-OOF vs test vs train class shares.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.ensemble.nested_blend_cw import fast_f1, load_members, nested_preds, simplex
from src.utils.core import ROOT


def main(exps, test_sub):
    recs, Ps, Ts, y, fold_of, ids, _, pc = load_members(exps)
    cl = np.array(recs[0]["classes"])
    K = len(cl)
    pred, _, per, chosen = nested_preds(Ps, y, fold_of, K, simplex(len(Ps)))
    print(f"nested macro-F1 {fast_f1(y, pred, K):.4f} | folds {np.round(per, 4).tolist()} | member weights {chosen}")
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    sub = pd.read_csv(ROOT / f"submissions/round2/{test_sub}.csv")
    t = pd.DataFrame({"F1": f, "precision": p, "recall": r, "n_true": np.bincount(y, minlength=K),
                      "train_%": np.bincount(y, minlength=K) / len(y) * 100,
                      "oof_pred_%": np.bincount(pred, minlength=K) / len(y) * 100,
                      "test_pred_%": sub.label.value_counts(normalize=True).reindex(cl).fillna(0).to_numpy() * 100},
                     index=cl)
    t["test/oof_share"] = t["test_pred_%"] / t["oof_pred_%"].clip(lower=0.01)
    print(t.round(3).sort_values("F1").to_string())
    cm = confusion_matrix(y, pred, labels=range(K)).astype(float)
    np.fill_diagonal(cm, 0)
    pairs = sorted(((cm[i, j], cl[i], cl[j]) for i in range(K) for j in range(K) if cm[i, j] > 0), reverse=True)[:12]
    print(f"\ntotal OOF errors {int(cm.sum()):,}; biggest confusion pairs (label -> predicted):")
    for n, a, b in pairs:
        print(f"  {a:20s} -> {b:20s} {int(n):5d}")
    groups = {"fishing": ["trawling", "longlining", "purse_seining", "research_survey", "mpa_fishing",
                          "unlicensed_fishing", "going_dark", "catch_transshipment"],
              "transit": ["cargo_transit", "tanker_transit", "sanctions_tanker", "gps_spoofing", "identity_swap"],
              "stationary": ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer", "rescue_assist"]}
    idx = {c: i for i, c in enumerate(cl)}
    for g, cs in groups.items():
        ii = [idx[c] for c in cs]
        within = cm[np.ix_(ii, ii)].sum()
        print(f"  group {g:10s}: within-group errors {int(within):5d}, mean F1 {t.loc[cs, 'F1'].mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--test-sub", default="submission003")
    a = ap.parse_args()
    main(a.exps, a.test_sub)
