"""Round 2 forensic audit of the baseline (aggregates only, no retraining).

Usage:  python -m research.modelling.r2_forensics [exp_id]   (default r2_e001_lgbm_base)
Prints: per-class OOF F1 + confusion matrix, predicted test mix vs train labels, top features,
and NESTED post-processing checks on the existing OOF (fold-wise: fit on 4 folds, score the 5th):
  (a) per-class weights (= r2_e003 method), (b) one-parameter prior power p / prior^alpha.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.ensemble.classweights import fit_weights
from src.utils.core import ROOT

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def nested(P, y, fold_of, fit, apply):
    out = np.zeros(len(y), dtype=int)
    per = []
    for k in sorted(set(fold_of)):
        tr, va = fold_of != k, fold_of == k
        par = fit(P[tr], y[tr])
        out[va] = apply(P[va], par).argmax(1)
        per.append(f1_score(y[va], out[va], average="macro"))
    return f1_score(y, out, average="macro"), np.array(per)


def main(exp="r2_e001_lgbm_base"):
    reg = {json.loads(l)["exp_id"]: json.loads(l) for l in open(ROOT / "experiments/results/registry.jsonl", encoding="utf-8")}
    rec = reg[exp]
    cl = np.array(rec["classes"])
    o = pd.read_parquet(ROOT / rec["artifacts"]["oof"])
    pc = [c for c in o.columns if c.startswith("p_")]
    P, y = o[pc].to_numpy(), o.y.to_numpy()
    pred = P.argmax(1)
    base = f1_score(y, pred, average="macro")
    print(f"== {exp}: OOF macro-F1 {base:.4f} | fold scores {[round(f['score'], 4) for f in rec['fold_scores']]}")

    f1 = f1_score(y, pred, average=None)
    te = pd.read_parquet(ROOT / rec["artifacts"]["test"])
    tmix = pd.Series(cl[te[pc].to_numpy().argmax(1)]).value_counts(normalize=True)
    t = pd.DataFrame({"n_train": pd.Series(y).map(dict(enumerate(cl))).value_counts(),
                      "train_%": pd.Series(cl[y]).value_counts(normalize=True) * 100,
                      "oof_pred_%": pd.Series(cl[pred]).value_counts(normalize=True) * 100,
                      "test_pred_%": tmix * 100,
                      "oof_F1": pd.Series(f1, index=cl),
                      "oof_recall": pd.Series(np.diag(confusion_matrix(y, pred)) / np.bincount(y, minlength=len(cl)), index=cl)})
    print(t.fillna(0).round(3).sort_values("oof_F1").to_string())

    short = {c: c[:8] for c in cl}
    cm = pd.DataFrame(confusion_matrix(y, pred), index=[short[c] for c in cl], columns=[short[c][:5] for c in cl])
    print("\n== OOF confusion matrix (rows = label, cols = predicted)")
    print(cm.to_string())
    off = confusion_matrix(y, pred).astype(float)
    np.fill_diagonal(off, 0)
    top = sorted(((off[i, j], cl[i], cl[j]) for i in range(len(cl)) for j in range(len(cl)) if off[i, j] > 0), reverse=True)[:10]
    print("top confusions (label -> predicted, count):", [(a, b, int(n)) for n, a, b in top])

    imp = pd.read_csv(ROOT / f"artifacts/reports/{exp}_importance.csv", index_col=0).iloc[:, 0]
    imp = imp / imp.sum() * 100
    print("\n== top-15 features by gain % :", ", ".join(f"{k} {v:.1f}" for k, v in imp.head(15).items()))
    for f in ("reg_last_change_days", "dt_q90", "dt_q50", "gap_dt_ratio", "turn_rate_q90"):
        if f in imp.index:
            print(f"   rank of {f}: {list(imp.index).index(f) + 1} ({imp[f]:.2f}% gain)")

    # nested post-processing (no retraining)
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    fold_of = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    print("\n== NESTED post-processing on existing OOF (fit on 4 folds, score held-out fold)")
    s_w, f_w = nested(P, y, fold_of, lambda P_, y_: fit_weights(P_, y_), lambda P_, w: P_ * w)
    alphas = np.round(np.arange(0, 1.55, 0.05), 2)

    def fit_alpha(P_, y_):
        prior = np.bincount(y_, minlength=P_.shape[1]) / len(y_)
        sc = [f1_score(y_, (P_ / prior ** a).argmax(1), average="macro") for a in alphas]
        return prior, alphas[int(np.argmax(sc))]
    s_a, f_a = nested(P, y, fold_of, fit_alpha, lambda P_, pa: P_ / pa[0] ** pa[1])
    base_f = np.array([f["score"] for f in rec["fold_scores"]])
    for name, s, f in (("per-class weights (18 params)", s_w, f_w), ("prior power alpha (1 param)", s_a, f_a)):
        print(f"  {name:32s} nested {s:.4f}  delta {s - base:+.4f}  folds better {int((f > base_f).sum())}/5  "
              f"fold deltas {np.round(f - base_f, 4).tolist()}")
    prior_all, a_all = fit_alpha(P, y)
    Tm = te[pc].to_numpy()
    w_all = fit_weights(P, y)
    print(f"  full-OOF alpha = {a_all}")
    mix = pd.DataFrame({"weights": pd.Series(cl[(Tm * w_all).argmax(1)]).value_counts(normalize=True) * 100,
                        "alpha": pd.Series(cl[(Tm / prior_all ** a_all).argmax(1)]).value_counts(normalize=True) * 100}).fillna(0)
    print("  test predicted mix % under each rule:")
    print(mix.round(1).T.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
