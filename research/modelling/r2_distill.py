"""Round 2 distillation (12 Dec, after submission007 scored 0.4126 public): a fold-internal teacher built from
submission007's recipe labels the 25,000 unlabelled Bay of Bengal ships (never test rows) for Round-2 students.

Teacher for outer fold k (declared ~07:00 IST, before it was computed):
  B_k  = 0.2 * e001_k + 0.2 * e076_k + 0.6 * e012_k on the unlabelled ships. These are submission007's final family
         weights (GBDT | adapted student | sequence nets). The members are the ones with fold-k models available
         on the unlabelled ships: e001 / e012 fold teachers (artifacts/semi/teacher_e0{01,12}.npz, re-derived
         bit-exactly in r2_s2_pseudo) and r2_e076 (G1-CE + S2d) re-trained by `r2_shift2 rerun_unl`. Each fold-k model
         was trained without fold k's labels.
  w_k  = class weights fitted (fit_w_fast) on the same blend of the members' OOF rows outside fold k (the nested
         convention used for every class-weight rule in this repo).
  Q_k  = xwt_ensemble.band_control(B_k * w_k) with submission007's bands (research_survey 6-13%, going_dark
         1.5-4.5%, every class <= 16%) applied to the unlabelled ships.
  pseudo-labels: S2b / S2d selection on Q_k (top 20% of each predicted class, at most 250 per class, weight 0.5).

  python -m research.modelling.r2_distill teacher        -> artifacts/semi/pl_r2t.npz (+ .json summary)
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import json
import sys

import numpy as np
import pandas as pd

from research.modelling import xwt_ensemble as X
from research.modelling.r2_s2_pseudo import CAP, FRAC, WEIGHT, class_topk
from src import run_cv
from src.ensemble.fastcw import fit_w_fast
from src.ensemble.nested_blend_cw import fast_f1
from src.utils.core import ROOT, read_jsonl

SEMI = ROOT / "artifacts/semi"
E076 = "r2_e076_tb_g1ce_s2d"
WEIGHTS = {"e001": 0.2, "e076": 0.2, "e012": 0.6}


def _members():
    """Members' OOF rows in the aligned canonical order (each checked against artifacts/xwt/aligned.npz, which proves
    row order and, for the re-trained e076, bit-exactness) and their fold-k scores on the unlabelled ships in
    data/processed/r2_unl_v1.parquet order."""
    D = X._data()
    ids = D["ids"].astype(str)
    uids = pd.read_parquet(ROOT / "data/processed/r2_unl_v1.parquet", columns=["id"]).id.astype(str).to_numpy()
    out = {}
    for name, f, key in (("e001", "teacher_e001.npz", "e001"), ("e012", "teacher_e012.npz", "e012"),
                         ("e076", f"{E076}_unl.npz", "tb076")):
        z = np.load(SEMI / f)
        oof = z["oof"]
        if "ids" in z.files:                             # r2_shift2 saves its own row ids
            oof = pd.DataFrame(oof, index=z["ids"].astype(str)).loc[ids].to_numpy()
        d = float(np.abs(oof - D[f"{key}__oof"]).max())
        print(f"{name}: max |OOF - aligned {key}| = {d:.2e}", flush=True)
        if d > 1e-6:
            raise SystemExit(f"{name} OOF does not match the aligned member {key}")
        pos = pd.Series(np.arange(len(z["uids"])), index=z["uids"].astype(str)).loc[uids].to_numpy()
        out[name] = (D[f"{key}__oof"], z["unl"][:, pos])
    return out, D["y"], D["fold"], ids, uids


def teacher():
    M, y, fo, ids, uids = _members()
    cl = [str(c) for c in X._data()["classes"]]
    r = cl.index("research_survey")
    oof = sum(w * M[m][0] for m, w in WEIGHTS.items())
    res = {"weight": WEIGHT, "uids": uids, "rule": "sub7 teacher: 0.2 e001 + 0.2 e076 + 0.6 e012, nested class "
           f"weights, sub7 bands on the unlabelled ships; top {FRAC} per class, cap {CAP}"}
    summary, pred = {"weights": WEIGHTS}, np.zeros(len(y), dtype=int)
    for k in range(5):
        tr, va = fo != k, fo == k
        w, s = fit_w_fast(oof[tr], y[tr], 18)
        pred[va] = (oof[va] * w).argmax(1)
        B = sum(wt * M[m][1][k] for m, wt in WEIGHTS.items())
        pre = (B * w).argmax(1)
        Mk = X.band_control(B * w)                       # submission007's bands (BANDS, MAX_CLASS 16)
        Q = Mk / Mk.sum(1, keepdims=True)
        idx, lab = class_topk(Q, FRAC, CAP)
        res[f"idx_{k}"], res[f"lab_{k}"] = idx, lab
        sh = np.bincount(Q.argmax(1), minlength=18) / len(Q) * 100
        summary[k] = {"research_pre_band": round(float((pre == r).mean() * 100), 2),
                      "research_post_band": round(float(sh[r]), 2), "max_post_band": [cl[int(sh.argmax())],
                                                                                     round(float(sh.max()), 2)],
                      "n": int(len(idx)), "per_class": np.bincount(lab, minlength=18).tolist(),
                      "train_fold_f1": round(float(s), 4)}
        print(f"fold {k}: research {summary[k]['research_pre_band']}% -> {summary[k]['research_post_band']}% of "
              f"unlabelled argmax, max {summary[k]['max_post_band']}, {len(idx)} pseudo-labels, per class "
              f"{summary[k]['per_class']}", flush=True)
    summary["teacher_nested_oof_f1"] = float(fast_f1(y, pred, 18))
    print(f"teacher nested OOF macro-F1 (Arabian Sea, reference only): {summary['teacher_nested_oof_f1']:.4f}")
    np.savez(SEMI / "pl_r2t.npz", **res)
    (SEMI / "pl_r2t.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    {"teacher": teacher}[sys.argv[1]]()
