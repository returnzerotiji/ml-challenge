"""Round 1: LightGBM + CNN probability blend with the CNN weight chosen by NESTED CV (same saved folds).
Reproduces the e013 procedure (its original one-off script was not saved).

For each outer fold k the weight is picked on the other 4 folds' OOF rows and applied to fold k; the
nested score is the macro-F1 of those out-of-sample blended predictions. The final weight is the most
frequent nested choice (ties -> smaller weight).

Usage:
  python -m research.modelling.r1_nested_blend <lgbm_exp[,lgbm_exp...]> <cnn_exp>        # report only
  (a comma-separated GBDT list = seed-runs of identical features, averaged with equal weight)
  python -m research.modelling.r1_nested_blend <lgbm_exp> <cnn_exp> --register <new_exp> --hypothesis "..."
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.utils.core import ROOT, append_jsonl, read_jsonl, run_metadata

REGISTRY = ROOT / "experiments/results/registry.jsonl"
FKEY = "round1_stratified_kfold_k5_r1_s42_h0.0"
GRID = np.round(np.arange(0.0, 0.301, 0.025), 3)
PC = [f"p_{i}" for i in range(5)]


def avg_frames(frames):
    out = frames[0].copy()
    for f in frames[1:]:
        assert (f.id.values == out.id.values).all()
    out[PC] = np.mean([f[PC].to_numpy() for f in frames], axis=0)
    return out


def f1(y, P):
    return f1_score(y, P.argmax(1), average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lgbm")
    ap.add_argument("cnn")
    ap.add_argument("--register")
    ap.add_argument("--hypothesis", default="")
    a = ap.parse_args()

    gb = a.lgbm.split(",")                      # several seed-runs of the same features -> equal average
    A = avg_frames([pd.read_parquet(ROOT / f"artifacts/oof/{e}.parquet") for e in gb])
    B = pd.read_parquet(ROOT / f"artifacts/oof/{a.cnn}.parquet")
    assert (A.id.values == B.id.values).all() and (A.y.values == B.y.values).all()
    y, PA, PB = A.y.to_numpy(), A[PC].to_numpy(), B[PC].to_numpy()
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{FKEY}.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()

    nested = np.zeros_like(PA)
    chosen = []
    for k in range(5):
        inn = fo != k
        w = max(GRID, key=lambda g: (round(f1(y[inn], (1 - g) * PA[inn] + g * PB[inn]), 6), -g))
        chosen.append(float(w))
        nested[fo == k] = (1 - w) * PA[fo == k] + w * PB[fo == k]
    cnt = Counter(chosen)
    w_final = min(cnt, key=lambda g: (-cnt[g], g))
    P = (1 - w_final) * PA + w_final * PB
    fs = [f1(y[fo == k], P[fo == k]) for k in range(5)]
    fa = [f1(y[fo == k], PA[fo == k]) for k in range(5)]
    fn = [f1(y[fo == k], nested[fo == k]) for k in range(5)]
    print(f"{a.lgbm} alone: OOF {f1(y, PA):.5f}")
    print(f"nested weights per fold: {chosen} -> final weight {w_final}")
    print(f"nested blend: OOF {f1(y, nested):.5f} (delta {f1(y, nested) - f1(y, PA):+.5f}); "
          f"per-fold delta {np.round(np.array(fn) - np.array(fa), 4).tolist()}")
    print(f"final-weight blend (in-sample weight): OOF {f1(y, P):.5f}")

    if a.register:
        if any(r["exp_id"] == a.register for r in read_jsonl(REGISTRY)):
            raise SystemExit(f"{a.register} already in registry")
        TA = avg_frames([pd.read_parquet(ROOT / f"experiments/predictions/{e}_test.parquet") for e in gb])
        TB = pd.read_parquet(ROOT / f"experiments/predictions/{a.cnn}_test.parquet")
        assert (TA.id.values == TB.id.values).all()
        T = TA[["id"]].copy()
        T[PC] = (1 - w_final) * TA[PC].to_numpy() + w_final * TB[PC].to_numpy()
        O = A[["id"]].copy()
        O[PC] = P
        O["y"] = y
        oof_p, te_p = ROOT / f"artifacts/oof/{a.register}.parquet", ROOT / f"experiments/predictions/{a.register}_test.parquet"
        O.to_parquet(oof_p, index=False)
        T.to_parquet(te_p, index=False)
        regs = {r["exp_id"]: r for r in read_jsonl(REGISTRY)}
        base = regs[gb[0]]
        rec = {"exp_id": a.register, "round": "round1", **run_metadata(), "hypothesis": a.hypothesis,
               "model": "blend", "members": [*gb, a.cnn],
               "weights": {**{e: (1 - w_final) / len(gb) for e in gb}, a.cnn: w_final},
               "seeds": sum((regs[e].get("seeds") or [] for e in gb), []),
               "nested_weights": chosen, "features": base.get("features", []) + ["cnn_spectra"],
               "validation": base["validation"], "fold_key": FKEY, "metric": "f1_macro",
               "greater_is_better": True,
               "fold_scores": [{"repeat": 0, "fold": k, "n_val": int((fo == k).sum()), "score": s} for k, s in enumerate(fs)],
               "cv_mean": float(np.mean(fs)), "cv_std": float(np.std(fs, ddof=1)), "oof_score": float(f1(y, P)),
               "nested_score": float(f1(y, nested)), "holdout_score": None, "classes": base.get("classes"),
               "config": base.get("config"),
               "artifacts": {"oof": str(oof_p.relative_to(ROOT)), "test": str(te_p.relative_to(ROOT))}}
        append_jsonl(REGISTRY, rec)
        print(f"registered {a.register}")


if __name__ == "__main__":
    main()
