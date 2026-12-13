"""Round 1: register the equal-weight average of several seed-runs of ONE configuration as its own experiment.
Nothing is tuned on OOF (equal weights), so the averaged OOF score is an honest CV estimate. Refuses if the
member configs differ in anything other than exp_id / seeds / hypothesis.

Usage: python -m research.modelling.r1_seed_average <new_exp_id> <exp> <exp> [...] --hypothesis "..."
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.utils.core import ROOT, append_jsonl, read_jsonl, run_metadata

REGISTRY = ROOT / "experiments/results/registry.jsonl"
FKEY = "round1_stratified_kfold_k5_r1_s42_h0.0"
PC = [f"p_{i}" for i in range(5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new_exp")
    ap.add_argument("members", nargs="+")
    ap.add_argument("--hypothesis", required=True)
    a = ap.parse_args()
    regs = {r["exp_id"]: r for r in read_jsonl(REGISTRY)}
    if a.new_exp in regs:
        raise SystemExit(f"{a.new_exp} already in registry")
    strip = lambda c: {k: v for k, v in c.items() if k not in ("exp_id", "seeds", "hypothesis")}
    base = regs[a.members[0]]
    for e in a.members[1:]:
        assert strip(regs[e]["config"]) == strip(base["config"]), f"{e} config differs from {a.members[0]}"
        assert regs[e]["fold_key"] == base["fold_key"] == FKEY

    O = [pd.read_parquet(ROOT / f"artifacts/oof/{e}.parquet") for e in a.members]
    T = [pd.read_parquet(ROOT / f"experiments/predictions/{e}_test.parquet") for e in a.members]
    for f in O[1:]:
        assert (f.id.values == O[0].id.values).all() and (f.y.values == O[0].y.values).all()
    for f in T[1:]:
        assert (f.id.values == T[0].id.values).all()
    oof, te = O[0][["id"]].copy(), T[0][["id"]].copy()
    oof[PC] = np.mean([f[PC].to_numpy() for f in O], axis=0)
    oof["y"] = O[0].y.to_numpy()
    te[PC] = np.mean([f[PC].to_numpy() for f in T], axis=0)

    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{FKEY}.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()
    y, p = oof.y.to_numpy(), oof[PC].to_numpy().argmax(1)
    fs = [float(f1_score(y[fo == k], p[fo == k], average="macro")) for k in range(5)]
    score = float(f1_score(y, p, average="macro"))

    oof_p, te_p = ROOT / f"artifacts/oof/{a.new_exp}.parquet", ROOT / f"experiments/predictions/{a.new_exp}_test.parquet"
    oof.to_parquet(oof_p, index=False)
    te.to_parquet(te_p, index=False)
    seeds = sum((regs[e].get("seeds") or [] for e in a.members), [])
    cfg = {**base["config"], "exp_id": a.new_exp, "seeds": seeds, "hypothesis": a.hypothesis}
    rec = {"exp_id": a.new_exp, "round": base["round"], **run_metadata(), "hypothesis": a.hypothesis,
           "model": base["model"], "model_params": base.get("model_params", {}), "members": a.members,
           "features": base.get("features", []), "n_features": base.get("n_features"), "validation": base["validation"],
           "fold_key": FKEY, "seeds": seeds, "metric": base["metric"], "greater_is_better": base["greater_is_better"],
           "fold_scores": [{"repeat": 0, "fold": k, "n_val": int((fo == k).sum()), "score": s} for k, s in enumerate(fs)],
           "cv_mean": float(np.mean(fs)), "cv_std": float(np.std(fs, ddof=1)), "oof_score": score,
           "holdout_score": None, "classes": base.get("classes"), "config_hash": base.get("config_hash"), "config": cfg,
           "artifacts": {"oof": str(oof_p.relative_to(ROOT)), "test": str(te_p.relative_to(ROOT))}}
    append_jsonl(REGISTRY, rec)
    print(f"registered {a.new_exp}: OOF {score:.5f} | folds {np.round(fs, 5).tolist()} | seeds {seeds}")


if __name__ == "__main__":
    main()
