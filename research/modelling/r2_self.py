"""Round 2 final swing 1 (user, 12 Dec ~09:20): fold-safe high-confidence self-training on the unlabelled Bay of Bengal ships.

Teacher for outer fold k (raw, no class weights, no caps): submission014's family weights on the members whose fold-k
models scored the 25,000 unlabelled ships: 0.2 e001 (GBDT family) + 0.2 e076 (adapted student) + 0.6 e012 (sequence
family); every fold-k model was trained without fold k's labels; test rows are never used. Pseudo-labels: per teacher
class the ships with max probability >= 0.70 (if fewer than 20, the 20 most confident ships of that class), at most 800
per class, weight 0.5. Student: LightGBM (Tab 3's V7A parameters, 130 rounds, seed 42, deterministic) on Tab 3's V7
features, Arabian Sea training folds + those ships; scored on fold k and on test (mean of the five fold models).

  python -m research.modelling.r2_self run       -> artifacts/tabdiv/st15.npz (oof / test in the canonical orders)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from research.modelling.r2_tabdiv import LGB_V7A, data
from src.utils.core import ROOT

SEMI, TD = ROOT / "artifacts/semi", ROOT / "artifacts/tabdiv"
TAU, KMIN, CAP, WEIGHT = 0.70, 20, 800, 0.5


def teacher_unl(uids):
    out = []
    for f in ("teacher_e001.npz", "r2_e076_tb_g1ce_s2d_unl.npz", "teacher_e012.npz"):
        z = np.load(SEMI / f)
        pos = pd.Series(np.arange(len(z["uids"])), index=z["uids"].astype(str)).loc[uids].to_numpy()
        out.append(z["unl"][:, pos])
    return [0.2 * out[0][k] + 0.2 * out[1][k] + 0.6 * out[2][k] for k in range(5)]


def select(T):
    lab, conf = T.argmax(1), T.max(1)
    idx = []
    for c in range(T.shape[1]):
        cand = np.where(lab == c)[0]
        cand = cand[np.argsort(-conf[cand], kind="stable")]
        hi = cand[conf[cand] >= TAU]
        idx.append((hi if len(hi) >= KMIN else cand[:KMIN])[:CAP])
    idx = np.concatenate(idx)
    return idx, lab[idx]


def run():
    import lightgbm as lgb
    tr, te, un, y, fo, ids, tids, cl = data()
    uids = pd.read_parquet(ROOT / "data/processed/r2_unl_v1.parquet", columns=["id"]).id.astype(str).to_numpy()
    U = un.loc[uids].to_numpy(np.float64)
    A, AT = tr.to_numpy(np.float64), te.to_numpy(np.float64)
    Ts = teacher_unl(uids)
    oof, test, scores = np.zeros((len(y), 18)), np.zeros((len(AT), 18)), []
    for k in range(5):
        t0 = time.time()
        trm, vam = fo != k, fo == k
        idx, lab = select(Ts[k])
        Xk = np.vstack([A[trm], U[idx]])
        yk = np.r_[y[trm], lab]
        wk = np.r_[np.ones(int(trm.sum())), np.full(len(idx), WEIGHT)]
        bst = lgb.train(LGB_V7A, lgb.Dataset(Xk, label=yk, weight=wk), num_boost_round=130)
        oof[vam] = bst.predict(A[vam])
        test += bst.predict(AT) / 5
        scores.append(float(f1_score(y[vam], oof[vam].argmax(1), average="macro")))
        print(f"fold {k}: {len(idx)} pseudo-labels (per class {np.bincount(lab, minlength=18).tolist()}), "
              f"macro-F1 {scores[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(TD / "st15.npz", oof=oof, test=test, ids=ids, tids=tids, scores=np.array(scores))
    print(f"student OOF macro-F1 {f1_score(y, oof.argmax(1), average='macro'):.4f}", flush=True)


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
