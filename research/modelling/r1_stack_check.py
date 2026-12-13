"""Round 1: ONE pre-declared stacking / meta-feature check on saved OOF probabilities (strict nested CV).

Base inputs: GBDT OOF/test probabilities (several seed-runs of the same features may be averaged) and the
saved e005 CNN OOF/test probabilities. All on the saved folds (round1_stratified_kfold_k5_r1_s42_h0.0).

Stacker S1 (declared before running): multinomial logistic regression on
    log p_gbdt (5), log p_cnn (5), and (log p_cnn - log p_gbdt) x {motor_base, compressor, conveyor_motor, pump, fan}
i.e. the CNN's trust may depend on mount and machine type. Standardised; C chosen from {0.003, 0.03, 0.3, 3}
by inner leave-one-fold-out LOG LOSS on the 4 outer-training folds only; refit; predict the outer fold.
Reference R (same code path): linear blend (1-w) p_gbdt + w p_cnn, w on a 0.025 grid chosen by inner macro-F1.

Acceptance: nested macro-F1 of S1 must beat BOTH the previous best nested score and R on the same inputs.

Usage: python -m research.modelling.r1_stack_check --prev-best 0.96977 <cnn_exp> <gbdt_exp> [<gbdt_exp> ...]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.core import ROOT

FKEY = "round1_stratified_kfold_k5_r1_s42_h0.0"
PC = [f"p_{i}" for i in range(5)]
CS = [0.003, 0.03, 0.3, 3.0]
GRID = np.round(np.arange(0.0, 0.301, 0.025), 3)


def avg_oof(exps):
    fr = [pd.read_parquet(ROOT / f"artifacts/oof/{e}.parquet") for e in exps]
    for f in fr[1:]:
        assert (f.id.values == fr[0].id.values).all()
    return fr[0].id.to_numpy(), fr[0].y.to_numpy(), np.mean([f[PC].to_numpy() for f in fr], axis=0)


def design(PG, PC_, ctx):
    lg, lc = np.log(np.clip(PG, 1e-6, 1)), np.log(np.clip(PC_, 1e-6, 1))
    d = lc - lg
    return np.hstack([lg, lc] + [d * ctx[:, [j]] for j in range(ctx.shape[1])])


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def mf1(y, P):
    return f1_score(y, P.argmax(1), average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cnn")
    ap.add_argument("gbdt", nargs="+")
    ap.add_argument("--prev-best", type=float, required=True)
    a = ap.parse_args()

    ids, y, PG = avg_oof(a.gbdt)
    _, yc, PCN = avg_oof([a.cnn])
    assert (y == yc).all()
    meta = pd.read_csv(ROOT / "data/raw/round1/train_machines.csv").set_index("id").loc[ids]
    ctx = np.column_stack([(meta.sensor_mount == "motor_base").to_numpy(float)] +
                          [(meta.machine_type == t).to_numpy(float) for t in ["compressor", "conveyor_motor", "pump", "fan"]])
    X = design(PG, PCN, ctx)
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{FKEY}.parquet")
    fo = folds[folds.repeat == 0].sort_values("row_idx").fold.to_numpy()

    S, R = np.zeros_like(PG), np.zeros_like(PG)
    cs, ws = [], []
    for k in range(5):
        out = fo != k
        inner = [j for j in range(5) if j != k]
        # S1: C by inner leave-one-fold-out log loss
        ll = {}
        for C in CS:
            Pin = np.zeros_like(PG)
            for j in inner:
                trn = out & (fo != j)
                Pin[fo == j] = lr(C).fit(X[trn], y[trn]).predict_proba(X[fo == j])
            ll[C] = log_loss(y[out], np.clip(Pin[out], 1e-7, 1), labels=range(5))
        C = min(ll, key=ll.get)
        cs.append(C)
        S[fo == k] = lr(C).fit(X[out], y[out]).predict_proba(X[fo == k])
        # R: linear blend weight by inner macro-F1
        w = max(GRID, key=lambda g: (round(mf1(y[out], (1 - g) * PG[out] + g * PCN[out]), 6), -g))
        ws.append(float(w))
        R[fo == k] = (1 - w) * PG[fo == k] + w * PCN[fo == k]

    fk = lambda P: np.array([mf1(y[fo == k], P[fo == k]) for k in range(5)])
    print(f"GBDT input: {' + '.join(a.gbdt)} (averaged) | CNN: {a.cnn}")
    print(f"GBDT alone           OOF macro-F1 {mf1(y, PG):.5f}  log loss {log_loss(y, np.clip(PG, 1e-7, 1)):.5f}")
    print(f"R linear blend nested macro-F1 {mf1(y, R):.5f}  log loss {log_loss(y, np.clip(R, 1e-7, 1)):.5f}  weights {ws}")
    print(f"S1 LR stacker nested  macro-F1 {mf1(y, S):.5f}  log loss {log_loss(y, np.clip(S, 1e-7, 1)):.5f}  C {cs}")
    print(f"S1 - R per fold: {np.round(fk(S) - fk(R), 4).tolist()} | S1 - GBDT per fold: {np.round(fk(S) - fk(PG), 4).tolist()}")
    p, ps, pr = PG.argmax(1), S.argmax(1), R.argmax(1)
    for nm, q in [("GBDT", p), ("R", pr), ("S1", ps)]:
        print(f"  {nm:5s} imb->healthy {int(((y == 2) & (q == 1)).sum())}  bear->healthy {int(((y == 0) & (q == 1)).sum())}"
              f"  healthy->imb {int(((y == 1) & (q == 2)).sum())}  errors {int((y != q).sum())}")
    acc = mf1(y, S) > max(a.prev_best, mf1(y, R))
    print(f"ACCEPT S1: {acc} (needs > max(prev best nested {a.prev_best:.5f}, R {mf1(y, R):.5f}))")


if __name__ == "__main__":
    main()
