"""Bit-exact fold-0 reproduction of a registered Tab-1 GPU sequence model (src.models.r2_seqnet2 cv).

Usage:  python -m research.modelling.tab1_repro_fold0 <exp_id>
Retrains fold 0 from the registered parameters (tensors, dropped groups, model, loss, epochs, seed, DANN lambda) with
the deterministic trainer and compares its validation-fold probabilities with the registered OOF rows of fold 0.
PASS = max |diff| == 0. Loading mirrors r2_seqnet2.cv; any divergence shows up as a mismatch, never as a false pass.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import run_cv
from src.models import r2_seqnet as base
from src.models import r2_seqnet2 as s2
from src.utils.core import ROOT, read_jsonl


def main(exp_id: str) -> bool:
    import torch
    rec = [r for r in read_jsonl(run_cv.REGISTRY) if r["exp_id"] == exp_id][-1]
    p = rec["model_params"]
    tr_z = np.load(base.CACHE / f"{p['tensors']}_train.npz")
    chans = list(tr_z["channels"])
    drop_ch = sorted({c for g in p["drop_groups"] for c in s2.SEA_SPECIFIC[g]} & set(chans))
    keep = np.array([i for i, c in enumerate(chans) if c not in drop_ch])
    order = pd.read_parquet(ROOT / "data/processed/r2_train_v1.parquet", columns=["id", "label"])
    pos = pd.Series(np.arange(len(tr_z["ids"])), index=tr_z["ids"]).loc[order.id].to_numpy()
    S = tr_z["S"][pos][:, :, keep] if len(keep) < len(chans) else tr_z["S"][pos]
    lens, st = tr_z["lens"][pos], tr_z["static"][pos]
    del tr_z
    classes = np.array(rec["classes"])
    y = order.label.map({c: i for i, c in enumerate(classes)}).to_numpy().astype(np.int64)
    folds = pd.read_parquet(ROOT / f"artifacts/oof/folds_{rec['fold_key']}.parquet")
    folds = folds[folds.repeat == 0]
    tr = folds.row_idx[folds.fold != 0].to_numpy()
    va = folds.row_idx[folds.fold == 0].to_numpy()
    Kc = len(classes)
    model_fn = s2.model_factory(p["model"], [chans[i] for i in keep])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    dummy = [(S[:1], lens[:1], st[:1])]
    if p.get("dann_lambda", 0) > 0:
        un_z = np.load(base.CACHE / f"{p['tensors']}_unl.npz")
        U = un_z["S"][:, :, keep] if len(keep) < len(chans) else un_z["S"]
        target = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in (U, un_z["lens"], un_z["static"]))
        del un_z, U
        from src.models.r2_seqnet3 import train_predict_dann
        pv, _ = train_predict_dann(S, lens, st, y, tr, va, dummy, Kc, p["seed"], p["epochs"], device, target,
                                   lam=p["dann_lambda"], model_fn=model_fn, loss_fn=s2.make_loss(p["loss"], Kc))
    else:
        pv, _ = base.train_predict(S, lens, st, y, tr, va, dummy, Kc, p["seed"], p["epochs"], device,
                                   model_fn=model_fn, loss_fn=s2.make_loss(p["loss"], Kc))
    of = pd.read_parquet(ROOT / rec["artifacts"]["oof"])
    pc = [c for c in of.columns if c.startswith("p_")]
    d = float(np.abs(of[pc].to_numpy()[va] - pv).max())
    ok = d == 0.0
    print(f"REPRO_FOLD0|{exp_id}|{'PASS' if ok else 'FAIL'}|max |diff| {d:.2e} on {len(va)} rows|{time.time() - t0:.0f}s "
          f"on {device}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
