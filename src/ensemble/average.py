"""Equal-weight probability average of several experiments on shared folds (e.g. seed averaging).

Usage:  python -m src.ensemble.average <new_id> <exp> <exp> [...]
OOF and test probabilities are averaged row-wise (aligned by id); per-fold scores use the persisted folds, so the
result is gated like any other experiment. Nothing is fitted, so no fold information is used.
"""
from __future__ import annotations

import copy
import sys

import numpy as np
import pandas as pd

from src import run_cv
from src.ensemble.nested_blend_cw import fast_f1, load_members
from src.utils import core


def run(new_id: str, exps: list[str]) -> dict:
    if any(r["exp_id"] == new_id for r in core.read_jsonl(run_cv.REGISTRY)):
        raise SystemExit(f"{new_id} already in registry")
    recs, Ps, Ts, y, fold_of, ids, t0, pc = load_members(exps)
    K = len(pc)
    P, T = np.mean(Ps, axis=0), np.mean(Ts, axis=0)
    fold_scores = [{"repeat": 0, "fold": int(k), "n_val": int((fold_of == k).sum()),
                    "score": fast_f1(y[fold_of == k], P[fold_of == k].argmax(1), K)} for k in sorted(set(fold_of))]
    id_col = recs[0]["config"]["data"]["id_col"]
    oof_path = core.ROOT / f"artifacts/oof/{new_id}.parquet"
    of = pd.concat([pd.DataFrame({id_col: ids}), pd.DataFrame(P, columns=pc)], axis=1)
    of["y"] = y
    of.to_parquet(oof_path, index=False)
    te = t0[[id_col]].copy()
    te[pc] = T
    te_path = core.ROOT / f"experiments/predictions/{new_id}_test.parquet"
    te.to_parquet(te_path, index=False)
    fs = np.array([f["score"] for f in fold_scores])
    rec = copy.deepcopy({k: recs[0][k] for k in ("round", "metric", "greater_is_better", "fold_key", "classes",
                                                 "validation", "config")})
    rec.update({"exp_id": new_id, **core.run_metadata(), "model": "average", "members": list(exps),
                "hypothesis": f"equal-weight average of {exps}", "fold_scores": fold_scores,
                "oof_score": fast_f1(y, P.argmax(1), K), "cv_mean": float(fs.mean()), "cv_std": float(fs.std(ddof=1)),
                "holdout_score": None,
                "artifacts": {"oof": str(oof_path.relative_to(core.ROOT)), "test": str(te_path.relative_to(core.ROOT))}})
    rec["config"]["exp_id"] = new_id
    core.append_jsonl(run_cv.REGISTRY, rec)
    print(f"{new_id}: OOF macro-F1 {rec['oof_score']:.4f} | folds {np.round(fs, 4).tolist()} | members {exps}")
    return rec


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
