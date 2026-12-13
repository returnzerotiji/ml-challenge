"""OOF-based blending with an honest (nested) estimate.

Usage:
    python -m src.ensemble.blend <blend_id> <exp_id> <exp_id> [...] [--rank]

1. Prediction correlation matrix (diversity check).
2. Non-negative weights summing to 1 fitted on the full OOF  -> used for test.
3. NESTED estimate: for each CV fold, fit weights on the other folds' OOF and
   score on the held fold. If the nested score does not beat the best single
   model, the blend is not justified.
Binary / regression only (1-d predictions). All experiments must share the
same fold_key so OOF rows are comparable.
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

from src.evaluation.metrics import get_metric
from src.run_cv import REGISTRY
from src.utils.core import ROOT, append_jsonl, read_jsonl


def fit_weights(P: np.ndarray, y: np.ndarray, metric) -> np.ndarray:
    k = P.shape[1]
    sign = -1 if metric.greater_is_better else 1
    obj = lambda w: sign * metric(y, P @ (np.abs(w) / np.abs(w).sum()))
    best = None
    for start in [np.full(k, 1 / k), *np.eye(k)]:
        r = minimize(obj, start + 1e-3, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    w = np.abs(best.x)
    return w / w.sum()


def blend(blend_id: str, exp_ids: list[str], rank: bool = False) -> dict:
    reg = {r["exp_id"]: r for r in read_jsonl(REGISTRY)}
    recs = [reg[e] for e in exp_ids]
    if len({r["fold_key"] for r in recs}) != 1:
        raise SystemExit("experiments use different folds; blend only on identical fold_key")
    metric = get_metric(recs[0]["metric"])
    id_col = recs[0]["config"]["data"]["id_col"]
    oofs = [pd.read_parquet(ROOT / r["artifacts"]["oof"]) for r in recs]
    tests = [pd.read_parquet(ROOT / r["artifacts"]["test"]) for r in recs]
    base = oofs[0][[id_col, "y"]]
    P = np.column_stack([base[[id_col]].merge(o, on=id_col)["pred"].to_numpy() for o in oofs])
    T = np.column_stack([tests[0][[id_col]].merge(t, on=id_col)["pred"].to_numpy() for t in tests])
    y = base["y"].to_numpy()
    if rank:
        P = np.column_stack([rankdata(c) / len(c) for c in P.T])
        T = np.column_stack([rankdata(c) / len(c) for c in T.T])

    corr = pd.DataFrame(P, columns=exp_ids).corr(method="spearman")
    singles = {e: metric(y, P[:, i]) for i, e in enumerate(exp_ids)}
    w = fit_weights(P, y, metric)
    full = metric(y, P @ w)

    # nested estimate using the shared folds (repeat 0)
    cv_cfg = recs[0]["config"]["validation"]
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{recs[0]['fold_key']}.parquet")
    f0 = folds[folds.repeat == 0].set_index("row_idx").fold
    # OOF rows are stored in CV-row order, filtered to validated rows
    fold_of_row = f0[f0 != -1].to_numpy()
    if len(fold_of_row) != len(y):
        raise SystemExit("fold/OOF length mismatch")
    nested_pred = np.zeros(len(y))
    for k in range(cv_cfg["n_splits"]):
        tr, va = fold_of_row != k, fold_of_row == k
        if va.sum() == 0:
            continue
        nested_pred[va] = P[va] @ fit_weights(P[tr], y[tr], metric)
    nested = metric(y, nested_pred)
    eq = metric(y, P.mean(axis=1))

    best_single = max(singles.values()) if metric.greater_is_better else min(singles.values())
    justified = metric.better(nested, best_single)
    test_pred = T @ w
    out_test = ROOT / f"experiments/predictions/{blend_id}_test.parquet"
    pd.DataFrame({id_col: tests[0][id_col].values, "pred": test_pred}).to_parquet(out_test, index=False)
    out_oof = ROOT / f"artifacts/oof/{blend_id}.parquet"
    pd.DataFrame({id_col: base[id_col].values, "pred": P @ w, "y": y}).to_parquet(out_oof, index=False)

    cfg = copy.deepcopy(recs[0]["config"])
    cfg["exp_id"] = blend_id
    rec = {"exp_id": blend_id, "round": recs[0]["round"], "model": "blend", "members": exp_ids,
           "weights": dict(zip(exp_ids, map(float, w))), "rank": rank, "metric": metric.name,
           "greater_is_better": metric.greater_is_better, "fold_key": recs[0]["fold_key"],
           "oof_score": float(full), "nested_score": float(nested), "equal_weight_score": float(eq),
           "single_scores": singles, "spearman_corr": corr.round(4).to_dict(), "justified": bool(justified),
           "cv_mean": float(nested), "cv_std": None, "holdout_score": None, "classes": recs[0].get("classes"),
           "hypothesis": f"blend of {exp_ids}", "config": cfg,
           "artifacts": {"oof": str(out_oof.relative_to(ROOT)), "test": str(out_test.relative_to(ROOT))}}
    append_jsonl(REGISTRY, rec)
    print(corr.round(4).to_string())
    print("singles:", {k: round(v, 6) for k, v in singles.items()})
    print(f"weights: {dict(zip(exp_ids, np.round(w, 4)))}")
    print(f"blend OOF (in-sample weights)={full:.6f}  nested={nested:.6f}  equal-weight={eq:.6f}  "
          f"best single={best_single:.6f}  justified={justified}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("blend_id")
    ap.add_argument("exp_ids", nargs="+")
    ap.add_argument("--rank", action="store_true", help="rank-average (useful for AUC-type metrics)")
    a = ap.parse_args()
    blend(a.blend_id, a.exp_ids, a.rank)


if __name__ == "__main__":
    main()
