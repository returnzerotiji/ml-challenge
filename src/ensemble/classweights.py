"""Macro-F1 alignment: per-class probability multipliers, fitted with an HONEST nested estimate.

argmax(p) maximises accuracy, not macro-F1; rare classes are under-predicted. We search weights w_c
(coordinate ascent on a log grid) so that argmax(p * w) maximises macro-F1.

Nested: for every fold k, weights are fitted on the OOF rows of the OTHER folds and applied to fold k.
The resulting per-fold scores are registered, so src.evaluation.gate can compare against the source
experiment on identical folds. Test predictions use weights fitted on all OOF rows.

Usage:  python -m src.ensemble.classweights <new_exp_id> <source_exp_id>
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import run_cv
from src.utils import core

GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 25))


def macro_f1(y, P, w, sample_weight=None):
    return f1_score(y, (P * w).argmax(1), average="macro", sample_weight=sample_weight)


def fit_weights(P: np.ndarray, y: np.ndarray, n_pass: int = 3, sample_weight=None) -> np.ndarray:
    """Coordinate ascent on per-class multipliers. `sample_weight` (optional) re-weights rows, e.g. by a
    target-domain / source-domain class-prior ratio to optimise macro-F1 under a different class mix."""
    w = np.ones(P.shape[1])
    best = macro_f1(y, P, w, sample_weight)
    for _ in range(n_pass):
        improved = False
        for c in range(P.shape[1]):
            for g in GRID:
                w2 = w.copy()
                w2[c] = g
                s = macro_f1(y, P, w2, sample_weight)
                if s > best + 1e-9:
                    best, w, improved = s, w2, True
        if not improved:
            break
    return w


def run(new_id: str, src_id: str) -> dict:
    reg = core.read_jsonl(run_cv.REGISTRY)
    if any(r["exp_id"] == new_id for r in reg):
        raise SystemExit(f"{new_id} already in registry")
    rec = [r for r in reg if r["exp_id"] == src_id][-1]
    if rec["config"]["task"]["type"] != "multiclass":
        raise SystemExit("multiclass only")
    id_col = rec["config"]["data"]["id_col"]
    oof = pd.read_parquet(core.ROOT / rec["artifacts"]["oof"])
    pcols = [c for c in oof.columns if c.startswith("p_")]
    P, y = oof[pcols].to_numpy(), oof["y"].to_numpy()
    folds = pd.read_parquet(core.ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    # OOF rows are the CV rows in order (no holdout in round 2); map row_idx -> fold
    if len(folds) != len(oof):
        raise SystemExit("fold file / OOF length mismatch (holdout present?)")
    fold_of = folds.sort_values("row_idx").fold.to_numpy()
    nested = np.zeros_like(P)
    fold_scores = []
    for k in sorted(set(fold_of)):
        tr, va = fold_of != k, fold_of == k
        w = fit_weights(P[tr], y[tr])
        nested[va] = P[va] * w
        fold_scores.append({"repeat": 0, "fold": int(k), "n_val": int(va.sum()),
                            "score": float(f1_score(y[va], nested[va].argmax(1), average="macro"))})
    w_all = fit_weights(P, y)
    nested_score = float(f1_score(y, nested.argmax(1), average="macro"))
    # artefacts: nested-adjusted OOF (rows renormalised), test with full-OOF weights
    norm = lambda M: M / M.sum(1, keepdims=True)
    of = pd.concat([oof[[id_col]], pd.DataFrame(norm(nested), columns=pcols)], axis=1)
    of["y"] = y
    oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
    of.to_parquet(oof_path, index=False)
    te = pd.read_parquet(core.ROOT / rec["artifacts"]["test"])
    te[pcols] = norm(te[pcols].to_numpy() * w_all)
    te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
    te.to_parquet(te_path, index=False)
    fs = np.array([f["score"] for f in fold_scores])
    new = copy.deepcopy({k: rec[k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                             "validation", "features", "n_features", "seeds", "config")})
    new.update({"exp_id": new_id, **core.run_metadata(), "model": f"{rec['model']}+classweights",
                "hypothesis": f"H2 macro-F1 alignment: nested per-class weights on {src_id}",
                "source": src_id, "class_weights": dict(zip(rec["classes"], np.round(w_all, 4).tolist())),
                "fold_scores": fold_scores, "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
                "oof_score": nested_score, "nested_score": nested_score, "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    new["config"]["exp_id"] = new_id
    core.append_jsonl(run_cv.REGISTRY, new)
    print(f"{new_id}: nested macro-F1 {nested_score:.6f} vs source OOF {rec['oof_score']:.6f}; "
          f"folds {[round(f['score'], 4) for f in fold_scores]}")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_id")
    ap.add_argument("source_id")
    a = ap.parse_args()
    run(a.new_id, a.source_id)


if __name__ == "__main__":
    main()
