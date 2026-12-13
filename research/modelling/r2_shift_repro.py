"""Full-chain reproduction of an S1 / S2 candidate: re-train the shift-adapted sequence / GBDT models from scratch
(pretraining included), compare every prediction with the registered experiment, then recompute the submission from
the re-trained predictions and compare its labels with the written CSV.

  python -m research.modelling.r2_shift_repro s1 <exp_id> [--epochs 20 --seed 7]
  python -m research.modelling.r2_shift_repro s2_e012 <exp_id> <pl.npz>
  python -m research.modelling.r2_shift_repro labels <design> <csv> <exp>=<npz> [<exp>=<npz> ...]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from src.ensemble.nested_blend_cw import load
from src.models import r2_shift as S
from src.utils.core import ROOT

REPRO = ROOT / "artifacts/ssl/repro"


def _compare(exp_id, R):
    _, o, t = load(exp_id)
    pc = [c for c in o.columns if c.startswith("p_")]
    d_oof = float(np.abs(o.set_index("id").loc[R["ids"], pc].to_numpy() - R["oof"]).max())
    d_te = float(np.abs(t.set_index("id").loc[R["tids"], pc].to_numpy() - R["test"]).max())
    ok = d_oof == 0 and d_te == 0
    print(f"REPRO_MODEL|{exp_id}|max |diff| OOF {d_oof:.2e}, test {d_te:.2e}|{'PASS' if ok else 'FAIL'}", flush=True)
    REPRO.mkdir(parents=True, exist_ok=True)
    np.savez(REPRO / f"repro_{exp_id}.npz", oof=R["oof"], test=R["test"], ids=R["ids"].astype(str),
             tids=R["tids"].astype(str))
    return ok


def s1(exp_id, epochs, seed):
    REPRO.mkdir(parents=True, exist_ok=True)
    S.SSL_DIR = REPRO                                   # the re-run pretraining writes here, never over the original
    ckpt = S.pretrain(epochs=epochs, seed=seed)
    a = torch.load(ckpt, weights_only=False)["backbone"]
    b = torch.load(ROOT / f"artifacts/ssl/e012_backbone_s{seed}.pt", weights_only=False)["backbone"]
    same = all(torch.equal(a[k], b[k]) for k in b) and set(a) == set(b)
    print(f"REPRO_BACKBONE|{'PASS' if same else 'FAIL'}|{len(b)} tensors", flush=True)
    return _compare(exp_id, S.run_folds(model_fn=S.pretrained_model_fn(ckpt))) and same


def s2_e012(exp_id, pl_path):
    z = np.load(pl_path, allow_pickle=False)
    pl = {k: (z[f"idx_{k}"], z[f"lab_{k}"], float(z["weight"])) for k in range(5)}
    return _compare(exp_id, S.run_folds(pl=pl))


def labels(design, csv, pairs):
    from research.modelling import r2_shift_gate as G
    override = {}
    _, o1, t1 = load(G.E001)                          # load_members aligns every member to e001's row order
    for p in pairs:
        exp, path = p.split("=", 1)
        z = np.load(ROOT / path)
        assert (o1["id"].astype(str).to_numpy() == z["ids"]).all() and (t1["id"].astype(str).to_numpy() == z["tids"]).all()
        override[exp] = (z["oof"], z["test"])
    return G.repro(design, csv, override)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["s1", "s2_e012", "labels"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.cmd == "s1":
        s1(a.args[0], a.epochs, a.seed)
    elif a.cmd == "s2_e012":
        s2_e012(a.args[0], ROOT / a.args[1])
    else:
        labels(a.args[0], a.args[1], a.args[2:])


if __name__ == "__main__":
    main()
